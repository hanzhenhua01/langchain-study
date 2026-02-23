# 开发一个web界面
import gradio as gr

# web界面中的核心函数
def add_message(chat_history, user_message):
    if user_message:
        chat_history.append({"role": "user", "content": user_message})
    return chat_history, ''


with gr.Blocks(title="多模态聊天机器人", theme=gr.themes.Soft()) as block:
    # 聊天历史记录的组件
    chatbot = gr.Chatbot(height=500, label="聊天机器人")

    with gr.Row():
        # 文字输入框
        with gr.Column(scale=4):
            user_input = gr.Textbox(label="输入", placeholder="请给机器人发送消息...", max_lines=5)
            submit_btm = gr.Button("发送", variant="primary")

        with gr.Column(scale=1):
            audio_input = gr.Audio(label="音频输入", sources=["microphone"], type="filepath", format="wav")

    user_input.submit(add_message, [chatbot, user_input], [chatbot, user_input])


if __name__ == "__main__":
    block.launch()
