import torch


class DeviceBytes:
    def __init__(self, pointer, size):
        self.__cuda_array_interface__ = {"version": 3, "shape": (size,), "typestr": "|u1",
                                         "data": (pointer, False)}

    def tensor(self):
        device = torch.device("cuda", torch.cuda.current_device())
        view = torch.as_tensor(self, device=device)
        assert view.data_ptr() == self.__cuda_array_interface__["data"][0]
        return view


def weight_view(base, entry):
    offset, size, dtype, shape = entry
    return base.narrow(0, offset, size).view(getattr(torch, dtype)).view(shape)
