"""Đăng ký kênh đặc trưng."""
from .base import (  # noqa: F401
    REGISTRY,
    Channel,
    ChannelContext,
    build_channels,
    channel_dim,
    channel_features,
    describe_channels,
    get_channel,
    register,
)
from . import builtin, dssp, external  # noqa: F401,E402  (nạp để đăng ký)

__all__ = [
    "REGISTRY", "Channel", "ChannelContext", "build_channels", "channel_dim",
    "channel_features", "describe_channels", "get_channel", "register",
]
