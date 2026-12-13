from contextvars import ContextVar
launch_callback = ContextVar("r6_launch_callback", default=None)
