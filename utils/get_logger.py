"""
Author       : gxs
Date         : 2025-12-15 21:33:24
LastEditors  : gxs
LastEditTime : 2025-12-15 21:33:36
FilePath     : /Tools/logger/get_logger.py
Description  :

Copyright (c) 2025 by gxs, All Rights Reserved.
"""

from contextlib import ContextDecorator
import datetime
import functools
import logging
import os
import subprocess


def get_logger(log_file_path, log_name, msg_fmt="%(message)s", log_level=logging.DEBUG):
    """
    @description: 获取一个logger,因为要记录的是终端的输出,
        日志的格式只记录msg不记录行号和时间等信息,同时将日志打印到终端
    @param log_file_path {} : 日志保存文件路径
    @param log_name {} : 日志的名称
    @param msg_fmt {} : 日志的格式,根据下方提示自由组合
        日志格式参考:
        %(asctime)s	日志记录的时间 (可读格式)
        %(filename)s	执行日志代码的文件名
        %(funcName)s	调用日志的函数名
        %(lineno)d	调用日志的行号（整数）
        %(levelname)s	日志级别 (DEBUG/INFO 等)
        %(message)s	日志的具体内容

    @param log_level {} :
    @return {}
    """
    # 判断保存日志的目录是否存在
    log_dir = os.path.dirname(log_file_path)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # 创建logger
    logger = logging.getLogger(log_name)
    # 设置日志级别
    logger.setLevel(logging.DEBUG)
    # 设置日志格式
    formatter = logging.Formatter(msg_fmt)
    # 设置日志文件
    file_handler = logging.FileHandler(log_file_path)
    # 设置日志级别
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    # 设置日志输出到终端
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(log_level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


class TimeFunctionExecution(ContextDecorator):
    """
    既能作为装饰器 (带logger参数), 又能作为上下文管理器使用的时间计算工具

    功能：
        1. 计算函数/代码块的执行时间
        2. 支持通过logger记录日志或直接打印结果
        3. 同时支持装饰器和with语句两种使用方式

    使用示例:
    ----------
    1. 作为装饰器 (带日志记录)
    @TimeFunctionExecution(logger)
    def func():
        pass

    2. 作为装饰器 (不带日志记录)
    @TimeFunctionExecution()
    def func():
        pass

    3. 作为上下文管理器 (带日志记录)
    with TimeFunctionExecution(logger):
        # 待计时的代码块
        time.sleep(1)

    4. 作为上下文管理器 (不带日志记录)
    with TimeFunctionExecution():
        # 待计时的代码块
        time.sleep(1)
    """

    def __init__(self, logger=None):
        self.logger = logger  # 日志实例
        self.start = datetime.datetime.now()  # 开始时间
        self.end = datetime.datetime.now()  # 结束时间
        self.func_name = None  # 被装饰函数的名称 (仅装饰器模式有效)

    def __enter__(self):
        """上下文管理器进入时：记录开始时间"""
        self.start = datetime.datetime.now()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器退出时：计算耗时并输出日志"""
        # 记录结束时间
        self.end = datetime.datetime.now()
        # 计算时间差
        delta = self.end - self.start

        # 分解时间差为天、时、分、秒 (支持毫秒级精度)
        days = delta.days
        total_seconds = delta.total_seconds()  # 总秒数 (含微秒)
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)

        # 构建耗时字符串 (仅保留非零部分)
        use_time_parts = []
        if days > 0:
            use_time_parts.append(f"{days}天")
        if hours > 0:
            use_time_parts.append(f"{hours}小时")
        if minutes > 0:
            use_time_parts.append(f"{minutes}分钟")
        # 保留两位小数的秒数 (含毫秒)
        use_time_parts.append(f"{seconds:.2f}秒")
        use_time_str = "".join(use_time_parts)

        # 构建日志信息 (区分装饰器和上下文管理器模式)
        if self.func_name:
            info = (
                f"函数 {self.func_name} 从 {self.start.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]} 开始运行, "
                f"到 {self.end.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]} 结束; 用时{use_time_str}"
            )
        else:
            info = (
                f"代码块从 {self.start.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]} 开始运行, "
                f"到{self.end.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}结束; 用时{use_time_str}"
            )

        # 输出日志 (有logger则用logger，否则直接打印)
        if self.logger is None:
            print(info)
        else:
            self.logger.info(info)

        # 返回False表示不抑制异常 (若代码块/函数抛出异常，会正常向上传播)
        return False

    def __call__(self, func):
        """装饰器的核心方法：包装被装饰函数"""

        @functools.wraps(func)  # 保留被装饰函数的元信息 (名称、文档字符串等)
        def wrapper(*args, **kwargs):
            self.func_name = func.__name__  # 记录函数名
            with self:  # 调用上下文管理器的逻辑
                return func(*args, **kwargs)

        return wrapper


def run_command(command: str, logger: logging.Logger):
    """
    @description:
        使用子进程的方式执行命令,子进程执行命令的时候主进程等待
        子进程执行过程中打印到终端上的所有信息主进程实时获取并保存到日志中
        捕捉子进程的异常,并打印到日志中
    @param command {str} : 要执行的命令
    @param logger {logging.Logger} : 日志记录器
    @return {}
    """
    # 针对Knight和yolo过程中的tqdm进度条做一些过滤,
    # 否则会出现进度条更新一次终端就会获取一次结果,会有大量的进度条打印到日志中
    # 启动一个子进程,使用环境变量传递路径信息
    # 使用 shell=True 时传入字符串；否则可传列表,如 ["ls", "-l"]
    proc = subprocess.Popen(
        command,
        shell=True,  # 表示启动一个 shell去执行命令,适合带 管道、重定向、通配符 等复杂命令。
        stdout=subprocess.PIPE,  # 为子进程创建一个输出管道(父进程可读)。
        stderr=subprocess.STDOUT,  # 将 stderr 合并到 stdout,即两者一起被捕获方便统一处理。
        bufsize=1,  # 如果子进程输出一行,就立即可读,不启用不会实时输出
        text=True,  # 将 stdout 从二进制字节解码为 Python 字符串
        universal_newlines=True,
    )  # 这三者配合实现实时逐行读取

    old_line = ""
    # 持续读取输出
    for line in proc.stdout:
        # .rstrip() 去除末尾换行,print 自带换行
        # 这是一些进度条的特征信息,只保留最后一行
        if (
            "%" in line  # yolov5中的进度条都有%
            and (
                "<" in line
                or "it/s" in line
                or "s/it" in line  # 一般的进度条都存在
                or "Run progress :" in line
                or "Profiling progress :" in line
                or "Translate progress:" in line
                or "CreateGroup progress:" in line
                or "Loading progress:" in line
                or "Optimize progress:" in line
            )
            or "Group optimize elapsed:" in line  # Knight会存在没有%的进度条,desc为这个,添加单独的过滤
        ):
            old_line = line.rstrip()
            print(f"\r{old_line}", end="")
        else:
            # 捕获的当前行不是tqdm
            if old_line != "":  # old_line记录了tqdm最后一次更新的结果
                print()  # 消除上面end=''的影响
                logger.info(old_line)  # 记录tqdm的最后一次更新
                old_line = ""  # 重置
            # 记录当前行结果
            logger.info(line.rstrip())

    # 关闭管道,释放资源。
    proc.stdout.close()

    # 等待子进程退出并获取退出码
    return_code = proc.wait()
    # 返回码是0说明是正常返回
    if return_code != 0:
        logger.error(f"Command exited with non-zero status {return_code}")
    else:
        logger.debug(f"Command finished successfully (exit code {return_code})")
    logger.info(msg=f"\n{'*' * 20}\n")

    return return_code
