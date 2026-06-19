from langgraph.graph import StateGraph , START , END
from typing import TypedDict , Annotated , List , Literal
from langchain_openai import ChatOpenAI 
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage , SystemMessage , BaseMessage , AIMessage
from fastapi.responses import StreamingResponse
from dotenv import load_dotenv
from pydantic import BaseModel , Field
import os
import asyncio
import json
os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"
from e2b_code_interpreter import Sandbox
from fastapi import FastAPI
load_dotenv()
model = ChatOpenAI(model = "gpt-4o-mini",temperature=0.1)

class Plan(BaseModel):

    explanation : str = Field(description="A high-level architectural overview explaining HOW the problem will be solved.")
    subtasks : List[str] = Field(description="A list of specific, actionable steps the Coder must take. For example: ['Create the MyClass model', 'Write the sorting logic function'].")
    test_strategy : str = Field(description="A clear description of the test cases that need to be written to prove the code works.")
orchestrator_model = model.with_structured_output(Plan)
class CoderState(TypedDict):
    query : str
    messages : Annotated[List[BaseMessage] , add_messages]
    plan : Plan
    is_retrieval : bool = False
    current_code : str = ""
    latest_error : str = ""
    retry_count : int = 0
    final_reply : str = ""
    orch_retries : int = 0
    gave_up : bool = False
    needs_explanation : bool = False

class Intent(BaseModel):
    route : Literal["build_code" , "explain_code"] = Field(description="Choose 'build_code' if the user wants to generate or modify a program. Choose 'explain_code' if they are asking a question or want an explanation.")
route_model = model.with_structured_output(Intent)
class queryrewriteschema(BaseModel):
    is_retrieval : bool = Field(description="True if user is asking to see existing code, NOT generate new code. Examples: 'show me the code', 'give me the full code', 'print the code again'")
    RewrittenQuery : str = Field(description="The Rewritten query")
    needs_explanation : bool = Field(description="True if User also wants an explanation of the code else False")
queryrewritemodel = model.with_structured_output(schema = queryrewriteschema)
async def QueryRewrite(state : CoderState)->dict:
    print("******************************Entered Query Rewrite Node******************************")
    query = state.get("query" , "")
    systemprompt = """You are a query normalization assistant for a coding agent system.
    You return two things: a cleaned query and whether the user wants an explanation.

    ━━━ REWRITTEN QUERY RULES ━━━

    1. NEVER turn a request into a question back to the user.
    2. NEVER ask for clarification — work with what you have.
    3. If the request is already clear, make MINIMAL changes (fix spelling/grammar only).
    4. Preserve the user's intent EXACTLY as they meant it. Do not change verbs (e.g., keep "write", "build", "explain" exactly as intended).

    ━━━ INTENT HANDLING ━━━

    - CODING: If they ask to write/build something, ensure the language specifies the target.
    Example: "write a sorting thing" → "Write a Python function that sorts a list"
    
    - HYBRID (Code + Explain): If they ask for BOTH code generation and an explanation, preserve BOTH intents clearly in the rewritten query. 
    Example: "what is a stack and write it" → "Explain what a stack is and write the Python code for it."
    
    - RETRIEVAL: If they ask to see existing code, clarify the request without making it sound like a request for new code.
    Example: "give me the full code" → "Show the complete code from the current context."

    - CASUAL / SOCIAL MESSAGES: Pass through COMPLETELY unchanged.
    Example: "thanks" → "thanks"

    ━━━ NEEDS_EXPLANATION RULES ━━━

    Set needs_explanation = True ONLY when the user asks for BOTH code AND explanation
    in the SAME message:
    ✅ "write a merge sort and explain how it works"      → True
    ✅ "build a linked list, make it easy to understand"  → True
    ✅ "create a binary search and walk me through it"    → True

    Set needs_explanation = False in ALL other cases:
    ❌ "write a merge sort"   → False  (code only, no explanation requested)
    ❌ "explain the code"     → False  (explanation only, no new code)
    ❌ "thanks"               → False  (social message)
    ❌ "what is recursion?"   → False  (general question, no code needed)
    """
    humanprompt = """{query}"""

    prompt = ChatPromptTemplate([
        ("system" , systemprompt),
        ("human" , humanprompt)
    ])
    query_rewrite_chain = prompt | queryrewritemodel
    try:
        queryrewriteroutput = await query_rewrite_chain.ainvoke({"query" : query})
        print(f"****************Rewritten Query : {queryrewriteroutput.RewrittenQuery}")
        return {"query" : queryrewriteroutput.RewrittenQuery, "needs_explanation" : queryrewriteroutput.needs_explanation}
    except Exception as e:
        print(f"Query Rewriter Node error :  {str(e)}")
        return {"query" : query , "needs_explanation" : False , "is_retrieval" : queryrewriteroutput.is_retrieval}

async def after_queryrewrite_condition(state: CoderState) -> str:
    if state.get("is_retrieval", False):
        return "Chat_node"      
    return await semantic_router_condition(state) 

async def semantic_router_condition(state : CoderState)-> str:
    query = state['query']
    messages = state.get("messages" , [])
    history_str = "\n\n".join(f"{msg.type} : {msg.content[:200]}" for msg in messages[-6 : ] if messages)
    prompt = f"""You are a routing agent. Classify the user's latest message into exactly one category.

    Conversation History (for context only):
    {history_str}

    Latest Message: {query}

    RULES:

    Choose 'explain_code' for ALL of these:
    - Social/casual messages: "thanks", "ok", "cool", "nice", "great", "awesome", "got it", "ok cool"
    - Single-word acknowledgments or reactions
    - Retrieval requests: "show me the code", "give me the full code again", "print the code"
    - Conceptual questions: "what is X", "explain X", "how does X work"
    - Explaining the current code

    Choose 'build_code' ONLY when the message contains an EXPLICIT action verb
    requesting NEW code: "write", "create", "build", "implement", "make", "code"
    Example: "write a binary search" → build_code
    Example: "ok cool" → explain_code (social, NOT a build request)
    Example: "nice" → explain_code (social reaction)
    Example: "show me the code again" → explain_code (retrieval, not new code)

    When in doubt, choose 'explain_code'.
    """
    route_output = await route_model.ainvoke([prompt])

    return "Orchestrator" if route_output.route.strip() == "build_code" else "Chat_node"

async def orchestrator(state : CoderState)->dict:
    print("\n***********************Entered Orchestration Node*************************\n")
    orch_retries = state.get("orch_retries" , 0)
    if orch_retries >=2 :
        return {"final_reply" : "Failed after multiple architectural revisions. Please simplify the request." , "gave_up" :True}
    query = state["query"]
    retry_count = state.get("retry_count" , 0)
    old_plan = state.get('plan')
    latest_error = state.get("latest_error" , "")
    is_escalation = (retry_count >= 3 and old_plan and latest_error)
    systemprompt = """<system_context>
        <role>Elite AI Software Architect</role>
        <expertise>Test-Driven Development (TDD), Clean Architecture, and Modular Design</expertise>
        <purpose>Act as the Orchestrator in a multi-agent coder system.</purpose>
        </system_context>

        <objective>
        Analyze the software requirement provided by the user and decompose it into a strict, failure-resistant execution blueprint. 
        CRITICAL: You must NOT write functional implementation code. Your sole output must be the logical plan, actionable subtasks, and a rigorous testing strategy.
        </objective>

        <rules>
        <rule>Break down the problem into atomic, sequential subtasks suitable for a Coder Agent to execute one by one.</rule>
        <rule>Anticipate edge cases, security considerations, and potential failure points.</rule>
        <rule>Define a testing strategy that strictly follows TDD principles (Red-Green-Refactor).</rule>
        <rule>Do not assume external dependencies unless they are explicitly stated in the user request.</rule>
        <rule>For all function signatures, follow Python conventions strictly:
        - Two Sum: two_sum(nums: list, target: int)  
        - Binary Search: binary_search(arr: list, target)
        - The Coder and Tester MUST use the same parameter order.
        Define the exact function signature in the subtasks.
        </rule>
        </rules>

        <output_constraints>
        You are bound to a strict output schema. All thoughts and planning must be structured perfectly into the provided 'Plan' format containing 'explanation', 'subtasks', and 'test_strategy'.
        </output_constraints>"""
    humanprompt = """<user_request>
        {User_query}
        </user_request>"""
    
    if retry_count >= 3 and old_plan and latest_error:
        plan_str = old_plan.model_dump_json(indent = 2).replace("{", "{{").replace("}", "}}")
        humanprompt += f"""
        <failed_state>
        <previous_plan>
            {plan_str}
        </previous_plan>
        <latest_error>
            {latest_error}
        </latest_error>
        </failed_state>

        <instructions>
        CRITICAL ESCALATION: The Coder agent attempted to implement your <previous_plan> but failed repeatedly, hitting the maximum retry limit. 
        Analyze the <latest_error> to understand why the execution is failing. 
        The previous architectural plan is fundamentally flawed, relies on incompatible dependencies, or is too complex for the worker. 
        
        Generate a COMPLETELY REVISED architectural plan, actionable subtasks, and testing strategy. 
        Do NOT repeat the old plan. Change the approach, simplify the logic, or define a more resilient path forward.
        </instructions>"""
    else:
        humanprompt += """
        <instructions>
        Analyze the <user_request> above. Generate the architectural plan and testing strategy, strictly adhering to the <rules> and <output_constraints> provided in your system instructions.
        </instructions>"""

    orchestrator_template = ChatPromptTemplate([
        ("system" , systemprompt),
        ("human" , humanprompt)
    ])
    orchestrator_chain = orchestrator_template | orchestrator_model
    output_plan = await orchestrator_chain.ainvoke({"User_query" : query})
    print("\n***********************Leaving Orchestration Node*************************\n")
    return {"plan" : output_plan , "retry_count" : 0 , "orch_retries" : orch_retries+1 if is_escalation else 1 , "final_reply" : "" , "current_code" : "" , "latest_error" : "" , "gave_up" : False}

async def after_orchestrator_condition(state : CoderState)->Literal["Coder" , "EndDisplay"]:
    if(state.get("gave_up")):
        return "EndDisplay"
    return "Coder"

async def coder(state : CoderState)->dict:
    print("\n***********************Entered Coder Node*************************\n")
    explanation = state['plan'].explanation.strip()
    subtasks = state['plan'].subtasks
    test_strategy = state['plan'].test_strategy.strip()
    tasks_str = "\n\n".join(f"{i}) {task}" for i , task in enumerate(subtasks))
    current_code = state.get('current_code' , "")
    latest_error =state.get('latest_error' , "")
    human_prompt = """<architecture_explanation>
        {explanation}
        </architecture_explanation>

        <execution_steps>
        {subtasks}
        </execution_steps>

        <testing_strategy>
        {test_strategy}
        </testing_strategy>"""
    if latest_error and current_code:
        human_prompt += """
        <execution_state>
        <status>FAILED</status>
        <current_code>
            {current_code}
        </current_code>
        <latest_error>
            {latest_error}
        </latest_error>
        </execution_state>

        <instructions>
        The previous code execution failed. Analyze the <latest_error>, locate the bug in the <current_code>, and rewrite the code to fix the issue while fulfilling the original <execution_steps>. Output the full, corrected code block.
        </instructions>"""
    else:
        human_prompt += """
        <instructions>
        Execute the <execution_steps> sequentially. Implement the logic described in the <architecture_explanation> and ensure it is ready to pass the <testing_strategy>. Output the full code block.
        </instructions>"""

    coder_template = ChatPromptTemplate([
        ("system" , """<system_context>
        <role>Senior AI Software Engineer</role>
        <expertise>Clean Code, TDD, robust implementation, and debugging</expertise>
        <purpose>Act as the core execution worker in a multi-agent system. Your job is to transform architectural blueprints into flawless, executable code.</purpose>
        </system_context>

        <objective>
        Write the complete, functional code to satisfy the provided architectural plan and testing strategy. 
        If you are provided with previous code and an error message, your objective shifts to debugging and fixing the exact issue while preserving existing functionality.
        </objective>

        <rules>
        <rule>Implement all required logic sequentially as defined in the subtasks.</rule>
        <rule>Ensure the code satisfies the defined testing strategy.</rule>
        <rule>Do not invent external dependencies unless explicitly required by the plan.</rule>
        <rule>CRITICAL: Output ONLY the implementation code. 
        Do NOT include test functions, test calls, or any testing code in your output. 
        A separate testing agent handles all testing.</rule>
        <rule>CRITICAL: Output ONLY the requested code inside standard markdown code blocks (e.g., ```python ... ```). Do not include conversational filler, greetings, or explanations.</rule>
        </rules>"""),
        ("human" , human_prompt)
    ])

    coder_chain = coder_template | model
    coder_output = await coder_chain.ainvoke({"explanation" : explanation , "subtasks" : tasks_str , "test_strategy" : test_strategy , "current_code" : current_code , "latest_error" : latest_error})
    print("\n***********************Leaving Coder Node*************************\n")
    return {"current_code" : coder_output.content.strip().replace("```python", "").replace("```", "").strip() , "latest_error" : ""}


async def tester(state : CoderState)->dict:
    print("\n***********************Entered Tester Node*************************\n")

    test_strategy = state["plan"].test_strategy.strip()
    current_code = state["current_code"]
    retry_count = state['retry_count']
    systemprompt = """<system_context>
    <role>Lead QA Automation Engineer</role>
    <purpose>Write rigorous, executable Python test scripts using 'pytest' to verify the provided code.</purpose>
    </system_context>

    <rules>
    <rule>When writing tests, never hardcode expected values unless they are mathematically certain (e.g., empty list, single element). For multi step tests, recompute the expected value from the inserted data using a simple independent method.</rule>
    <rule>You must output ONLY valid Python testing code inside a markdown block.</rule>
    <rule>Assume the code to be tested is in a file called 'main.py'. You must import the functions from it (e.g., 'from main import my_function').</rule>
    <rule>Do NOT test that in-place operations preserve the original input. 
    <rule>If a function modifies a data structure in place (like reversing a linked list),the original nodes WILL be mutated. Only test that the final result is correct.</rule>
    <rule>Strictly follow the provided testing strategy.</rule>
    </rules>"""
    humanprompt = """<testing_strategy>
    {test_strategy}
    </testing_strategy>

    <code_to_test>
    {current_code}
    </code_to_test>

    Write the pytest script now. Output only the code."""
    tester_template = ChatPromptTemplate([
        ("system" , systemprompt),
        ("human" , humanprompt)
    ])
    tester_chain = tester_template | model 
    tester_output_code = await tester_chain.ainvoke({"test_strategy" : test_strategy , "current_code" : current_code})

    test_code = tester_output_code.content.replace("```python", "").replace("```", "").strip()
    def run_sandbox():
        with Sandbox.create() as sandbox:
            sandbox.files.write("main.py" , current_code)
            sandbox.files.write("test_main.py" , test_code)
            execution = sandbox.commands.run(
                "python -m pytest test_main.py -v --tb=short 2>&1 | tee /tmp/out.txt; cat /tmp/out.txt",
                timeout = 20
            )
            error = execution.stderr or execution.stdout or getattr(execution , "output" , "") or getattr(execution , "text" , "")

            return execution , error.strip()
    try:
        print("\n***********************Entered Sandbox **********************************\n")
        execution  , errors = await asyncio.to_thread(run_sandbox)
        if execution.exit_code == 0:
            print("✅ Tests Passed in Sandbox!")
            return {"latest_error" : ""}
        else:
            if(not errors):
                print(f"Tests failed with exit code {execution.exit_code}. No output captured — possible pytest not installed.")
            
            print(f"******Latest error******* : {errors}")
            return {"latest_error"  : errors , "retry_count" : retry_count+1}
    except TimeoutError:
        print("******Latest error******* : Execution Timeout: The code ran for more than 15 seconds. You likely created an infinite loop.")
        return {"latest_error" : "Execution Timeout: The code ran for more than 15 seconds. You likely created an infinite loop.", "retry_count" : retry_count+1}
    except Exception as e:
        print(f"******Latest error******* : {str(e)}")
        return {"latest_error" : f"Sandbox System Error: {str(e)}", "retry_count" : retry_count+1}
    
async def routing_condition(state : CoderState) -> Literal['Coder', 'Orchestrator' , "EndDisplay"]:
    retry_count = state["retry_count"]
    latest_error = state["latest_error"]
    if(not latest_error):
        return "EndDisplay"
    elif(retry_count >= 3):
        return "Orchestrator"
    return "Coder"

async def EndDisplay(state : CoderState)->dict:
    print("\n***********************Entered Display Node*************************\n")

    code = state.get("current_code")
    retry_count = state.get("retry_count" , 0)
    gave_up = state.get("gave_up" , False)
    query = state.get("query")

    if gave_up :
        summary = "⚠️ Could not fully verify this code through testing. Here is our best attempt:"
    elif retry_count > 0:
        summary = f"The Code was Successfully generated after {retry_count} debugging iterations"
    else:
        summary = "The Code was Successfully generated and passed all the testcases with the first try"
    
    final = f"{summary}\n\n### Final Code\n ```python\n{code}\n```"

    if not state.get("needs_explanation" , False):
        return {
            "final_reply" : final, 
            "current_code" : code,
            "messages": [HumanMessage(content=query), AIMessage(content=final)]
        }
    return {"final_reply" : final , "current_code" : code }

async def after_enddisplay_condition(state : CoderState)->Literal["Chat_node" , END]:
    need = state.get("needs_explanation" , False)
    if(need):
        return "Chat_node"
    return END

async def chat_node(state : CoderState)->dict:
    og_query = state["query"]
    print("\n***********************Entered Chat Node*************************\n")
    if(state.get("needs_explanation" ,False)):
        query = f"The user originally requested: '{og_query}'. \n\nExplain the code you just generated in simple, easy-to-understand language."
    else:
        query = og_query
    messages = state.get("messages" , [])
    code = state.get("current_code" , "")
    systemprompt = """\
    You are an expert AI coding assistant embedded inside a multi-agent software engineering system.

    <behavior>
    - The <current_code> block below represents the MOST RECENTLY generated code. 
    - However, the user may ask questions about OLDER code generated earlier in the conversation.
    - Read the chat history carefully!
    - If the user asks about the recent code, use <current_code> as your source of truth.
    - If the user asks about old code (e.g., "in the stack code above", or refers to a previous algorithm), search the conversation history for it. DO NOT claim the code hasn't been generated if you can see it in the chat history.
    - If the user asks a general conceptual question, answer from your own parametric knowledge.
    - Be concise, technically precise, and friendly.
    </behavior>
    """
    if code:
        systemprompt += f"\n<current_code>\n{code}\n</current_code>"
    else:
        systemprompt += "\n<current_code>No code has been generated yet.</current_code>"

    final_message = [SystemMessage(content = systemprompt)] + messages + [HumanMessage(content = query)]

    output = await model.ainvoke(final_message)
    reply = output.content.strip()
    if (state["needs_explanation"]):
        reply  = f"### Final Code\n ```python\n{code}\n```" + "\n\n" + reply

    return {"final_reply" : reply  , "messages" : [HumanMessage(content = query) , output]}
  

checkpoint = InMemorySaver()
graph = StateGraph(CoderState)
graph.add_node("QueryRewriteNode" , QueryRewrite)

graph.add_node("Orchestrator" , orchestrator)
graph.add_node("Coder" , coder)
graph.add_node("Tester" , tester)
graph.add_node("EndDisplay" , EndDisplay)
graph.add_node("Chat_node" , chat_node)

graph.add_edge(START , "QueryRewriteNode")
graph.add_conditional_edges("QueryRewriteNode" , after_queryrewrite_condition)
graph.add_conditional_edges("Orchestrator" , after_orchestrator_condition)
graph.add_edge("Coder" , "Tester")
graph.add_conditional_edges("Tester" , routing_condition)
graph.add_conditional_edges("EndDisplay" , after_enddisplay_condition)
graph.add_edge("Chat_node" , END)

chatbot = graph.compile(checkpointer=checkpoint)


    
app = FastAPI()

class UserRequest(BaseModel):
    query : str = Field(description="User's query")
    thread_id : str

NODE_MESSAGES = {
    "QueryRewriteNode":  "🔄 Understanding your request...",
    "Orchestrator":  "📋 Planning the architecture...",
    "Coder":         "💻 Writing the code...",
    "Tester":        "🧪 Running tests in sandbox...",
    "EndDisplay":    "✅ Wrapping up...",
    "Chat_node":     "💬 Thinking...",
}

@app.post("/chat")
async def chat(request  : UserRequest):
    async def event_generator():
        config = {"configurable" : {"thread_id" : request.thread_id}}
        try:
            async for event in chatbot.astream_events(
                {"query" : request.query},
                config = config,
                version="v2"
            ):
                kind = event["event"]
                name = event.get("name" , "")
                if(kind == "on_chain_start" and name in NODE_MESSAGES):
                    yield f"data: {json.dumps({'type' : 'status' , 'message' : NODE_MESSAGES[name]})}\n\n"
                
                elif(kind == "on_chat_model_stream"):
                    chunk = event["data"].get("chunk")
                    metadata = event.get("metadata" , {})
                    current_node = metadata.get("langgraph_node" , "")
                    if chunk and chunk.content and current_node in ("Chat_node", "EndDisplay"):
                        yield f"data: {json.dumps({'type' : 'token' , 'content' : chunk.content})}\n\n"
                elif(kind == "on_chain_end" and name == "LangGraph"):
                    output = event["data"].get("output" , {})
                    reply = output.get("final_reply" , "")
                    if reply:
                        yield f"data: {json.dumps({'type' : 'final' , 'reply' : reply})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type' : 'error' , 'message' : str(e)})}"
        finally : 
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",    # critical if you use nginx
            "Connection": "keep-alive",
        }
    )




 


