import logging
from logging import Logger, StreamHandler
from concurrent_log_handler import ConcurrentTimedRotatingFileHandler
from pathlib import Path


# 因为现在项目中大量使用了logging.info, logging.error等，而不是logging.getLogger(), 所以不能通过白名单过滤，只能在这里过滤掉打日志比较多的常见库, 避免三方库日志刷屏
noisy_libraries = [
    "urllib3",
    "urllib3.connectionpool",
    "requests",
    "httpx",
]

uvicorn_libraries = [
    "uvicorn",
    "uvicorn.access",
    "uvicorn.error",
]


class TimedRotatingLogConfig:
    # 日志文件的名字是根据app_name-info_level组装的，如果在引用的地方加了新的app_name, 那么那个模块的日志会写入新文件
    def __init__(self):
        self.log_dir = Path('logs')
        self.log_dir.mkdir(exist_ok=True)

    def get_logger(self, name: str):
        """设置支持午夜轮转的并发安全logger"""
        logger = logging.getLogger(name)  # 设置 root logger的Handler
        if not logger.handlers:
            logger.setLevel(logging.INFO)
            filter_worker_noisy_log()
            # self._add_timed_handler(logger)  # 目前先只把日志打到控制台
            self._add_console_handler(logger)
        return logger

    def _add_timed_handler(self, logger: Logger):
        """添加并发安全的时间轮转处理器"""
        log_file = self.log_dir / "agent.log"

        handler = ConcurrentTimedRotatingFileHandler(
            filename=str(log_file),
            when='midnight',  # 关键参数：每天午夜
            interval=1,  # 每天一次
            encoding='utf-8',
            utc=False,  # 使用本地时间
            backupCount=7  # 保留7天日志
        )
        handler.setLevel(logging.INFO)
        fmt = '[%(asctime)s]-[%(name)s]-[%(levelname)s]-[%(filename)s:line %(lineno)s]-%(message)s'
        formatter = logging.Formatter(fmt, datefmt='%Y-%m-%d %H:%M:%S')
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    @staticmethod
    def _add_console_handler(logger: Logger):
        handler = StreamHandler()  # 默认输出到 sys.stderr
        handler.setLevel(logging.INFO)
        fmt = '[%(asctime)s]-[%(name)s]-[%(levelname)s]-[%(filename)s:line %(lineno)s]-%(message)s'
        formatter = logging.Formatter(fmt, datefmt='%Y-%m-%d %H:%M:%S')
        handler.setFormatter(formatter)
        handler.setFormatter(formatter)
        logger.addHandler(handler)


def filter_worker_noisy_log():
    for lib in noisy_libraries:  # 对于三方库，只保留error log
        logging.getLogger(lib).setLevel(logging.ERROR)

    for lib in uvicorn_libraries:  # uvicorn的access log在子进程中也过滤掉，middleware中已经打印过
        logging.getLogger(lib).setLevel(logging.ERROR)


log_config = TimedRotatingLogConfig()
def get_logger(name: str):
    return log_config.get_logger(name)
