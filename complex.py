from dotenv import load_dotenv
from typing import Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

load_dotenv()

llm = init_chat_model(model="gpt-4o-mini", temperature=0)

class MessageClassifier(BaseModel):
    """
    Pydantic model để phân loại loại tin nhắn.
    Sử dụng để xác định xem tin nhắn cần phản hồi cảm xúc hay logic.
    """
    message_type: Literal["emotional", "logical"] = Field(
        ..., description="Classify if the message requires an emotional (therapist) or logical response."
    )

class State(TypedDict):
    """
    Định nghĩa cấu trúc state cho LangGraph.
    Chứa danh sách tin nhắn và loại tin nhắn đã phân loại.
    """
    messages: Annotated[list, add_messages]
    message_type: str | None

def _get_content(msg) -> str:
    """
    Hàm tiện ích để lấy nội dung tin nhắn.
    
    Args:
        msg: Tin nhắn có thể là dict {"content": ...} hoặc BaseMessage object
    
    Returns:
        str: Nội dung tin nhắn dưới dạng chuỗi
    
    Note:
        Hỗ trợ cả dict và BaseMessage để tương thích với nhiều định dạng
    """
    # Support both dict {"content": ...} and BaseMessage has .content
    return msg["content"] if isinstance(msg, dict) else getattr(msg, "content", "")

def classify_message(state: State):
    """
    Phân loại tin nhắn của người dùng thành 'emotional' hoặc 'logical'.
    
    Args:
        state: State hiện tại chứa danh sách tin nhắn
    
    Returns:
        dict: Chứa message_type đã phân loại
    
    Process:
        1. Lấy tin nhắn cuối cùng từ state
        2. Sử dụng LLM với structured output để phân loại
        3. Trả về kết quả phân loại
    """
    last_message = state["messages"][-1]
    user_text = _get_content(last_message)
    classifier = llm.with_structured_output(MessageClassifier)
    result = classifier.invoke([
        {"role": "system", "content": (
            "Classify the user message as either:\n"
            "- 'emotional': if it asks for emotional support, therapy, feelings, personal problems\n"
            "- 'logical': if it asks for facts, information, analysis, or practical solutions"
        )},
        {"role": "user", "content": user_text}
    ])
    return {"message_type": result.message_type}

def router(state: State):
    """
    Router function để quyết định luồng xử lý tiếp theo.
    
    Args:
        state: State hiện tại chứa message_type đã phân loại
    
    Returns:
        dict: Chỉ định node tiếp theo ('therapist' hoặc 'logical')
    
    Logic:
        - Nếu message_type là 'emotional' → chuyển đến therapist
        - Nếu message_type là 'logical' → chuyển đến logical agent
    """
    return {"next": "therapist" if state.get("message_type") == "emotional" else "logical"}

def therapist_agent(state: State):
    """
    Agent trị liệu viên - xử lý tin nhắn cần phản hồi cảm xúc.
    
    Args:
        state: State hiện tại chứa tin nhắn người dùng
    
    Returns:
        dict: Chứa phản hồi từ therapist agent
    
    Behavior:
        - Thể hiện sự đồng cảm và thấu hiểu
        - Đặt câu hỏi khám phá nhẹ nhàng
        - Tránh đưa ra giải pháp logic trừ khi được yêu cầu
        - Tập trung vào cảm xúc và trải nghiệm cá nhân
    """
    user_text = _get_content(state["messages"][-1])
    reply = llm.invoke([
        {"role": "system", "content": (
            "You are a compassionate therapist. Show empathy, validate feelings, ask gentle probing questions. "
            "Avoid giving logical how-to solutions unless asked."
        )},
        {"role": "user", "content": user_text}
    ])
    # Trả về dict để thống nhất định dạng
    return {"messages": [{"role": "assistant", "content": _get_content(reply)}]}

def logical_agent(state: State):
    """
    Agent logic - xử lý tin nhắn cần phản hồi thực tế và phân tích.
    
    Args:
        state: State hiện tại chứa tin nhắn người dùng
    
    Returns:
        dict: Chứa phản hồi từ logical agent
    
    Behavior:
        - Cung cấp thông tin thực tế và chính xác
        - Phản hồi ngắn gọn và có cấu trúc
        - Đưa ra các bước thực hiện cụ thể
        - Tránh đề cập đến cảm xúc
        - Tập trung vào giải pháp thực tế
    """
    user_text = _get_content(state["messages"][-1])
    reply = llm.invoke([
        {"role": "system", "content": (
            "You are a purely logical assistant. Be factual, concise, step-by-step. "
            "Avoid addressing emotions."
        )},
        {"role": "user", "content": user_text}
    ])
    return {"messages": [{"role": "assistant", "content": _get_content(reply)}]}

# Xây dựng LangGraph workflow
graph_builder = StateGraph(State)
graph_builder.add_node("classifier", classify_message)
graph_builder.add_node("router", router)
graph_builder.add_node("therapist", therapist_agent)
graph_builder.add_node("logical", logical_agent)

# Định nghĩa luồng xử lý
graph_builder.add_edge(START, "classifier")
graph_builder.add_edge("classifier", "router")
graph_builder.add_conditional_edges("router", lambda s: s.get("next"),
                                    {"therapist": "therapist", "logical": "logical"})
graph_builder.add_edge("therapist", END)
graph_builder.add_edge("logical", END)

graph = graph_builder.compile()

def run_chatbot():
    """
    Hàm chính để chạy chatbot với giao diện dòng lệnh.
    
    Flow:
        1. Khởi tạo state ban đầu
        2. Vòng lặp nhận input từ người dùng
        3. Thêm tin nhắn vào state
        4. Chạy graph để xử lý
        5. Hiển thị phản hồi
        6. Lặp lại cho đến khi người dùng thoát
    
    Commands:
        - 'exit' hoặc 'quit': Thoát khỏi chatbot
        - Bất kỳ tin nhắn nào khác: Được xử lý bởi workflow
    """
    state: State = {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."}
        ],
        "message_type": None
    }
    while True:
        user_input = input("Message: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("Bye")
            break

        state["messages"] = state.get("messages", []) + [
            {"role": "user", "content": user_input}
        ]
        
        state = graph.invoke(state)

        if state.get("messages"):
            print("Assistant:", _get_content(state["messages"][-1]))

if __name__ == "__main__":
    run_chatbot()
