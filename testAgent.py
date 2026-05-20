import os
os.environ["OPENAI_API_KEY"] = "sk-IhKtJhqCaMZf7KouHPRSGD_aHNQrBkzulvcCfMv7"
os.environ["OPENAI_BASE_URL"] = "https://ciyuanx.io/v1"

from wren_langchain import WrenToolkit
from langchain.agents import create_agent

toolkit = WrenToolkit.from_project(".")

agent = create_agent(
    model="openai:gpt-5.4",
    tools=toolkit.get_tools(),
    system_prompt=toolkit.system_prompt(),
)

inputs = {"messages": [
    {"role": "user", "content": "宁德市 行政区划代码 是什么"}
]}

for chunk in agent.stream(inputs, stream_mode="updates"):
    for node_name, node_output in chunk.items():
        print(f"\n{'='*60}")
        print(f"[{node_name}]")
        print(f"{'='*60}")
        for msg in node_output.get("messages", []):
            print(f"  类型: {type(msg).__name__}")
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    print(f"  调用工具: {tc['name']}")
                    print(f"  参数: {tc['args']}")
            if hasattr(msg, "content") and msg.content:
                print(f"  内容: {msg.content}")