import argparse
import asyncio
import logging
import os

import dingtalk_stream
from dingtalk_stream import AckMessage
from dotenv import load_dotenv

from deepagent_todo import TodoDeepAgent

load_dotenv()
DINGDING_ID = os.getenv("DINGDING_ID")
DINGDING_SECRET = os.getenv("DINGDING_SECRET")


def setup_logger():
    logger = logging.getLogger("dingtalk_todo")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(name)-8s %(levelname)-8s %(message)s "
                "[%(filename)s:%(lineno)d]"
            )
        )
        logger.addHandler(handler)
    return logger


def define_options():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--client_id",
        default=DINGDING_ID,
        dest="client_id",
        help="app_key or suite_key from https://open-dev.dingtalk.com",
    )
    parser.add_argument(
        "--client_secret",
        default=DINGDING_SECRET,
        dest="client_secret",
        help="app_secret or suite_secret from https://open-dev.dingtalk.com",
    )
    return parser.parse_args()


class EchoTextHandler(dingtalk_stream.ChatbotHandler):
    def __init__(self, todo_agent: TodoDeepAgent, logger: logging.Logger = None):
        super().__init__()
        self.todo_agent = todo_agent
        if logger:
            self.logger = logger

    async def _reply(self, text, incoming_message):
        await asyncio.to_thread(self.reply_text, text, incoming_message)

    async def process(self, callback: dingtalk_stream.CallbackMessage):
        incoming_message = dingtalk_stream.ChatbotMessage.from_dict(callback.data)

        if incoming_message.message_type != "text" or not incoming_message.text:
            await self._reply("请发送文字消息来创建待办任务。", incoming_message)
            return AckMessage.STATUS_OK, "OK"

        subject = (incoming_message.text.content or "").strip()
        if not subject:
            await self._reply("待办内容不能为空，请重新输入。", incoming_message)
            return AckMessage.STATUS_OK, "OK"

        userid = incoming_message.sender_staff_id
        if not userid:
            self.logger.warning("无法从钉钉消息中获取 senderStaffId")
            await self._reply("无法获取发送人信息，待办任务创建失败。", incoming_message)
            return AckMessage.STATUS_OK, "OK"

        try:
            answer = await asyncio.to_thread(self.todo_agent.ask, subject, userid)
        except Exception:
            self.logger.exception("DeepAgent 处理用户 %s 的待办请求失败", userid)
            await self._reply("待办请求处理失败，请稍后重试。", incoming_message)
        else:
            self.logger.info("DeepAgent 已完成用户 %s 的待办请求", userid)
            await self._reply(answer or "请求已处理。", incoming_message)

        return AckMessage.STATUS_OK, "OK"


def main():
    logger = setup_logger()
    options = define_options()
    if not options.client_id or not options.client_secret:
        raise SystemExit("缺少 DINGDING_ID 或 DINGDING_SECRET，请检查 .env 配置")

    todo_agent = TodoDeepAgent.from_env()
    credential = dingtalk_stream.Credential(options.client_id, options.client_secret)
    client = dingtalk_stream.DingTalkStreamClient(credential)
    client.register_callback_handler(
        dingtalk_stream.chatbot.ChatbotMessage.TOPIC,
        EchoTextHandler(todo_agent, logger),
    )
    client.start_forever()


if __name__ == "__main__":
    main()
