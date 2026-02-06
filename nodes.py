import torch
from comfy.comfy_types import IO, ComfyNodeABC, InputTypeDict, FileLocator

class AlwaysEqualProxy(str):
    def __eq__(self, _):
        return True

    def __ne__(self, _):
        return False
any_type = AlwaysEqualProxy("*")


class LatentUnsqueeze:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "dim": ("INT", {"default": 0, "min": 0, "max": 3, "step": 1}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "process_latent"
    CATEGORY = "latent/utils"

    def process_latent(self, latent, dim):
        # 提取 latent 中的 samples 張量
        samples = latent["samples"]
        if dim is None:
            raise ValueError("For unsqueeze operation, dim must be specified.")
        processed = torch.unsqueeze(samples, dim=dim)
        
        # 回傳處理後的 latent 字典
        return ({"samples": processed},)
    
class LatentSqueeze:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "dim": ("INT", {"default": 0, "min": 0, "max": 3, "step": 1}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "process_latent"
    CATEGORY = "latent/utils"

    def process_latent(self, latent, dim):
        # 提取 latent 中的 samples 張量
        samples = latent["samples"]
        if dim is not None:
            processed = torch.squeeze(samples, dim=dim)
        else:
            processed = torch.squeeze(samples)

        
        # 回傳處理後的 latent 字典
        return ({"samples": processed},)

class TensorShowShape:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"tensor": (any_type,)}, "optional": {},
                "hidden": {"unique_id": "UNIQUE_ID", "extra_pnginfo": "EXTRA_PNGINFO"
                           }}

    RETURN_TYPES = ()
    RETURN_NAMES = ()
    OUTPUT_NODE = True
    FUNCTION = "process_tensor"
    CATEGORY = "tensor/utils"

    def process_tensor(self, tensor, unique_id=None, extra_pnginfo=None):
        shapes = []

        def tensorShape(tensor):
            if isinstance(tensor, dict):
                for k in tensor:
                    tensorShape(tensor[k])
            elif isinstance(tensor, list):
                for i in range(len(tensor)):
                    tensorShape(tensor[i])
            elif hasattr(tensor, 'shape'):
                shapes.append(list(tensor.shape))

        tensorShape(tensor)
        return {"ui": {"text": shapes}}

class TensorGetShape:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "tensor": (any_type,),
                "return_index": ("INT", {"default": 0, "min": 0, "max": 10, "step": 1}),
            }
        }

    RETURN_TYPES = ("shape",)
    RETURN_NAMES = ("shape",)
    FUNCTION = "process_tensor"
    CATEGORY = "tensor/utils"

    def process_tensor(self, tensor, return_index=0): # get first shape
        shape_list = []

        def tensorShape(tensor):
            if isinstance(tensor, dict):
                for k in tensor:
                    tensorShape(tensor[k])
            elif isinstance(tensor, list):
                for i in range(len(tensor)):
                    tensorShape(tensor[i])
            elif hasattr(tensor, 'shape'):
                shape_list.append(list(tensor.shape))
        tensorShape(tensor)
        if len(shape_list) > return_index:
            return (shape_list[return_index],)
        else:
            return ([],)

class TensorSqueeze:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "tensor": (any_type,),
                "dim": ("INT", {"default": 0, "min": 0, "max": 10, "step": 1}),
            }
        }

    RETURN_TYPES = (any_type,)
    FUNCTION = "process_tensor"
    CATEGORY = "tensor/utils"

    def process_tensor(self, tensor, dim):
        if (type(tensor) is torch.Tensor):
            if dim is not None:
                processed = torch.squeeze(tensor, dim=dim)
            else:
                processed = torch.squeeze(tensor)
        elif isinstance(tensor, list):
            for i in range(len(tensor)):
                tensor[i] = self.process_tensor(tensor[i], dim)[0]
        elif isinstance(tensor, dict):
            for k in tensor:
                tensor[k] = self.process_tensor(tensor[k], dim)[0]
            processed = tensor
        else:
            processed = tensor

        return (processed,)

class TensorUnsqueeze:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "tensor": (any_type,),
                "dim": ("INT", {"default": 0, "min": 0, "max": 10, "step": 1}),
            }
        }

    RETURN_TYPES = (any_type,)
    FUNCTION = "process_tensor"
    CATEGORY = "tensor/utils"

    def process_tensor(self, tensor, dim):
        if(type(tensor) is torch.Tensor):
            processed = torch.unsqueeze(tensor, dim=dim)
        elif isinstance(tensor, list):
            for i in range(len(tensor)):
                tensor[i] = self.process_tensor(tensor[i], dim)[0]
        elif isinstance(tensor, dict):
            for k in tensor:
                tensor[k] = self.process_tensor(tensor[k], dim)[0]
            processed = tensor
        else:
            processed = tensor
        return (processed,)

class TensorEmpty:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "shape": ("shape",),
            }
        }

    RETURN_TYPES = (any_type,)
    FUNCTION = "process_tensor"
    CATEGORY = "tensor/utils"

    def process_tensor(self, shape):
        tensor = torch.empty(shape)
        return (tensor,)

class DictGetItem:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "dictionary": (any_type,),
                "key": (IO.STRING, {"multiline": True, "dynamicPrompts": True, "tooltip": "target key to get value from dictionary"}),
            }
        }

    RETURN_TYPES = (any_type,)
    FUNCTION = "process_dict"
    CATEGORY = "dict/utils"

    def process_dict(self, dictionary, key):
        if isinstance(dictionary, dict) and key in dictionary:
            return (dictionary[key],)
        else:
            return (None,)

class ListGetIndex:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "lst": (any_type,),
                "index": ("INT", {"default": 0, "min": 0, "max": 100, "step": 1}),
            }
        }

    RETURN_TYPES = (any_type,)
    FUNCTION = "process_list"
    CATEGORY = "list/utils"

    def process_list(self, lst, index):
        if isinstance(lst, list) and 0 <= index < len(lst):
            return (lst[index],)
        else:
            return (None,)


# 註冊節點
NODE_CLASS_MAPPINGS = {
    "LatentSqueeze": LatentSqueeze,
    "LatentUnsqueeze": LatentUnsqueeze,
    "TensorShowShape": TensorShowShape,
    "TensorSqueeze": TensorSqueeze,
    "TensorUnsqueeze": TensorUnsqueeze,
    "TensorEmpty": TensorEmpty,
    "TensorGetShape": TensorGetShape,
    "DictGetItem": DictGetItem,
    "ListGetIndex": ListGetIndex,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LatentSqueeze": "Latent Squeeze",
    "LatentUnsqueeze": "Latent Unsqueeze",
    "TensorShowShape": "Tensor Show Shape",
    "TensorSqueeze": "Tensor Squeeze",
    "TensorUnsqueeze": "Tensor Unsqueeze",
    "TensorEmpty": "Tensor Empty",
    "TensorGetShape": "Tensor Get Shape",
    "DictGetItem": "Dict Get Item",
    "ListGetIndex": "List Get Index",
}