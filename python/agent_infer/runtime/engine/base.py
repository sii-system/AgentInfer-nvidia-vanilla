from abc import ABC, abstractmethod


class Engine(ABC):
    # Engine 管理 GPU 提交和完成等待；采样等角色专属能力由具体实现提供。
    @abstractmethod
    def forward(self, inputs):
        pass

    @abstractmethod
    def wait_result(self, context, read=True):
        pass

    @abstractmethod
    def close(self):
        pass
