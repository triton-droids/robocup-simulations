"""Stand-in for booster_interface.srv: the booster_rpc_service type."""

from __future__ import annotations

from .msg import BoosterApiReqMsg, BoosterApiRespMsg


class RpcService:
    class Request:
        def __init__(self) -> None:
            self.msg = BoosterApiReqMsg()

    class Response:
        def __init__(self, status: int = 0, body: str = "") -> None:
            self.msg = BoosterApiRespMsg(status=status, body=body)
