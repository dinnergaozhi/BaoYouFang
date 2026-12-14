from typing import TypeVar, Generic, List
from pydantic import BaseModel,ConfigDict

# 数据校验的基类
class BaseSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

# 定义通用范型
T = TypeVar("T")

class BaseResult(BaseModel,Generic[T]):
    """通用分页查询结果"""

    items: List[T]
    page: int
    page_size: int
    total: int