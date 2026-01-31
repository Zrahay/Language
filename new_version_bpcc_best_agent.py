import os
import time
import requests
from typing import Annotated, Sequence, TypedDict, List, Dict

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from datasets import load_dataset
import sacrebleu

from langchain_core.messages import BaseMessage, ToolMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langchain_core.runnables import RunnableConfig

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END


load_dotenv()

TOOL_CALL_COUNT = 0
GEMINI_CALL_COUNT = 0

USE_GEMINI = True
SLEEP_BETWEEN_SAMPLES = 10.0
NUM_SAMPLES = 50

def load_bpcc_mai_subset(k: int = 5):

    print("Loading BPCC Daily dataset (mai_Deva)...")

    ds = load_dataset("ai4bharat/BPCC", "daily")

    mai = ds["mai_Deva"].shuffle(seed=42)

    samples = []

    for i in range(min(k, len(mai))):
        samples.append({
            "id": i,
            "source": mai[i]["src"],
            "reference": mai[i]["tgt"],
        })

    return samples


class TranslateInput(BaseModel):
    text: str = Field(description="Text to translate")


@tool("indilingo_translate", args_schema=TranslateInput)
def indilingo_translate(text: str):
    """Translate text using the IndiLingo translation API."""

    global TOOL_CALL_COUNT
    TOOL_CALL_COUNT += 1

    API_URL = "https://indilingo.onrender.com/translate"
    API_TOKEN = os.getenv("API_TOKEN")

    headers = {
        "Authorization": f"Bearer {API_TOKEN}",
        "Content-Type": "application/json",
    }

    
    payload = {
        "text": text,
        "source_language_id": "maithili",
        "target_language_id": "eng",
    }

    resp = requests.post(API_URL, json=payload, headers=headers, timeout=120)
    resp.raise_for_status()

    translated = resp.json().get("translated_text", "")

    print("RAW TOOL OUTPUT:", translated)

    return translated


tools = [indilingo_translate]
tools_by_name = {t.name: t for t in tools}



class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    number_of_steps: int


llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-pro",
    temperature=0.0,
    google_api_key=os.getenv("GEMINI_API_KEY"),
    max_retries=2,
)

model = llm.bind_tools(tools)

SYSTEM_PROMPT = """
You are an expert translation agent.

Follow this reasoning process:

1. First, translate the sentence yourself.
2. Then call indilingo_translate to obtain another translation.
3. Use the indilingo_translate output to refine your translation.
4. Give the final answer.

Your final response should contain ONLY the final translation.
"""

def call_model(state: AgentState, config: RunnableConfig):

    global GEMINI_CALL_COUNT
    GEMINI_CALL_COUNT += 1
    response = model.invoke(
        [{"role": "system", "content": SYSTEM_PROMPT}] + list(state["messages"]),
        config,
    )
    return {"messages": [response]}


def call_tool(state: AgentState):
    outputs = []
    last_msg = state["messages"][-1]

    for tool_call in last_msg.tool_calls:
        tool_fn = tools_by_name[tool_call["name"]]
        tool_result = tool_fn.invoke(tool_call["args"])

        outputs.append(
            ToolMessage(
                content=tool_result,
                name=tool_call["name"],
                tool_call_id=tool_call["id"],
            )
        )

    return {"messages": outputs}


def should_continue(state: AgentState):
    last_msg = state["messages"][-1]

    if last_msg.tool_calls:
        return "continue"

    return "end"


graph = StateGraph(AgentState)

graph.add_node("model", call_model)
graph.add_node("tool", call_tool)

graph.set_entry_point("model")

graph.add_conditional_edges(
    "model",
    should_continue,
    {
        "continue": "tool",
        "end": END,
    },
)

graph.add_edge("tool", "model")

app = graph.compile()


def run_bpcc_subset(app, samples: List[Dict], sleep_s: float):
    

    results = []

    for i, sample in enumerate(samples):
        start_gemini = GEMINI_CALL_COUNT
        start_tool = TOOL_CALL_COUNT

        src_text = sample["source"]
        ref_text = sample["reference"]

        
        print(f"SAMPLE {i+1}/{len(samples)}")
        
        print("SOURCE:", src_text)

        inputs = {
            "messages": [
                HumanMessage(content=f"""
Translate the following text into Maithili.

Text:
{src_text}
""")
            ],
            "number_of_steps": 0,
        }
        for state in app.stream(
                inputs,
                config={"recursion_limit": 6},
                stream_mode="values"
        ):
            pass

        final_message = state["messages"][-1]
        pred = final_message.text()

        print("PRED:", pred)
        print("REF :", ref_text)
        print("Total Gemin Calls: ", GEMINI_CALL_COUNT - start_gemini)
        print("Total Tool Calls: ", TOOL_CALL_COUNT -start_tool)

        results.append({
            "id": sample["id"],
            "source": src_text,
            "prediction": pred,
            "reference": ref_text,
        })

        time.sleep(sleep_s)

    return results




def compute_bleu(predictions: List[str], references: List[str]):
    bleu = sacrebleu.corpus_bleu(predictions, [references])
    return bleu


if __name__ == "__main__":

    print("Loading BPCC subset...")
    bpcc_samples = load_bpcc_mai_subset(k=NUM_SAMPLES)

    print(f"Loaded {len(bpcc_samples)} samples.")

    results = run_bpcc_subset(
        app=app,
        samples=bpcc_samples,
        sleep_s=SLEEP_BETWEEN_SAMPLES,
    )

    preds = [r["prediction"] for r in results]
    refs  = [r["reference"] for r in results]

    bleu = compute_bleu(preds, refs)

    print("BLEU SCORE")
    print(bleu)
    print("BLEU score:", bleu.score)
