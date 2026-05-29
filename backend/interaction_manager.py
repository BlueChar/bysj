"""
交互管理器 - 管理智能体与用户的补充交互
"""
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, field
from enum import Enum
import json


class InteractionType(Enum):
    """交互类型"""
    CONFIRMATION = "confirmation"      # 确认信息
    INFORMATION_REQUEST = "information_request"  # 请求补充信息
    OPTION_SELECTION = "option_selection"  # 选项选择
    CORRECTION = "correction"          # 修正信息


class InteractionStatus(Enum):
    """交互状态"""
    PENDING = "pending"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


@dataclass
class Interaction:
    """交互对象"""
    id: str
    type: InteractionType
    message: str
    options: List[Dict[str, Any]] = field(default_factory=list)
    required: bool = True
    status: InteractionStatus = InteractionStatus.PENDING
    response: Any = None
    step_context: str = ""  # 关联的分析步骤
    
    def to_dict(self):
        return {
            "id": self.id,
            "type": self.type.value,
            "message": self.message,
            "options": self.options,
            "required": self.required,
            "status": self.status.value,
            "response": self.response,
            "step_context": self.step_context
        }


class InteractionManager:
    """交互管理器"""
    
    def __init__(self):
        self.interactions: Dict[str, Interaction] = {}
        self.current_step: str = ""
        self.callbacks: Dict[str, Callable] = {}
    
    def add_callback(self, event: str, callback: Callable):
        """添加回调函数"""
        self.callbacks[event] = callback
    
    def remove_callback(self, event: str):
        """移除回调函数"""
        if event in self.callbacks:
            del self.callbacks[event]
    
    def _trigger_callback(self, event: str, **kwargs):
        """触发回调"""
        if event in self.callbacks:
            try:
                self.callbacks[event](**kwargs)
            except Exception as e:
                print(f"⚠️ 回调执行失败: {e}")
    
    def create_confirmation(self, message: str, step_context: str = "") -> str:
        """创建确认交互"""
        interaction_id = f"confirm_{len(self.interactions) + 1}"
        self.interactions[interaction_id] = Interaction(
            id=interaction_id,
            type=InteractionType.CONFIRMATION,
            message=message,
            options=[
                {"value": "yes", "label": "确认"},
                {"value": "no", "label": "修改"}
            ],
            required=True,
            step_context=step_context
        )
        self._trigger_callback("interaction_created", interaction=self.interactions[interaction_id])
        return interaction_id
    
    def create_info_request(self, message: str, options: List[Dict[str, Any]] = None, 
                          required: bool = True, step_context: str = "") -> str:
        """创建信息请求交互"""
        interaction_id = f"request_{len(self.interactions) + 1}"
        self.interactions[interaction_id] = Interaction(
            id=interaction_id,
            type=InteractionType.INFORMATION_REQUEST,
            message=message,
            options=options or [],
            required=required,
            step_context=step_context
        )
        self._trigger_callback("interaction_created", interaction=self.interactions[interaction_id])
        return interaction_id
    
    def create_option_selection(self, message: str, options: List[Dict[str, Any]], 
                              step_context: str = "") -> str:
        """创建选项选择交互"""
        interaction_id = f"select_{len(self.interactions) + 1}"
        self.interactions[interaction_id] = Interaction(
            id=interaction_id,
            type=InteractionType.OPTION_SELECTION,
            message=message,
            options=options,
            required=True,
            step_context=step_context
        )
        self._trigger_callback("interaction_created", interaction=self.interactions[interaction_id])
        return interaction_id
    
    def create_correction(self, message: str, current_value: Any, step_context: str = "") -> str:
        """创建修正交互"""
        interaction_id = f"correct_{len(self.interactions) + 1}"
        self.interactions[interaction_id] = Interaction(
            id=interaction_id,
            type=InteractionType.CORRECTION,
            message=message,
            options=[{"value": current_value, "label": f"当前值: {current_value}"}],
            required=False,
            step_context=step_context,
            response=current_value
        )
        self._trigger_callback("interaction_created", interaction=self.interactions[interaction_id])
        return interaction_id
    
    def respond(self, interaction_id: str, response: Any) -> bool:
        """响应用户交互"""
        if interaction_id not in self.interactions:
            return False
        
        interaction = self.interactions[interaction_id]
        interaction.response = response
        interaction.status = InteractionStatus.COMPLETED
        
        self._trigger_callback("interaction_completed", interaction=interaction)
        return True
    
    def cancel(self, interaction_id: str) -> bool:
        """取消交互"""
        if interaction_id not in self.interactions:
            return False
        
        self.interactions[interaction_id].status = InteractionStatus.CANCELLED
        self._trigger_callback("interaction_cancelled", interaction_id=interaction_id)
        return True
    
    def get_pending_interactions(self, step_context: str = "") -> List[Interaction]:
        """获取待处理的交互"""
        if step_context:
            return [
                i for i in self.interactions.values()
                if i.status == InteractionStatus.PENDING and i.step_context == step_context
            ]
        return [i for i in self.interactions.values() if i.status == InteractionStatus.PENDING]
    
    def get_interaction(self, interaction_id: str) -> Optional[Interaction]:
        """获取指定交互"""
        return self.interactions.get(interaction_id)
    
    def clear_completed(self):
        """清理已完成的交互"""
        completed_ids = [
            id for id, interaction in self.interactions.items()
            if interaction.status != InteractionStatus.PENDING
        ]
        for id in completed_ids:
            del self.interactions[id]
    
    def has_pending(self) -> bool:
        """是否有待处理的交互"""
        return any(i.status == InteractionStatus.PENDING for i in self.interactions.values())
    
    def reset(self):
        """重置所有交互"""
        self.interactions.clear()
        self.current_step = ""


# 全局交互管理器实例
interaction_manager = InteractionManager()


class CaseAnalysisState:
    """案件分析状态"""
    
    def __init__(self):
        self.data: Dict[str, Any] = {
            "case_info": {},
            "law_retrieval": {},
            "case_comparison": {},
            "penalty_calculation": {}
        }
        self.validation_errors: List[Dict[str, str]] = []
    
    def update_case_info(self, info: Dict[str, Any]):
        """更新案件信息"""
        self.data["case_info"].update(info)
        self._validate_case_info()
    
    def update_law_retrieval(self, laws: Dict[str, Any]):
        """更新法规检索结果"""
        self.data["law_retrieval"].update(laws)
    
    def update_case_comparison(self, comparison: Dict[str, Any]):
        """更新案例比对结果"""
        self.data["case_comparison"].update(comparison)
    
    def update_penalty_calculation(self, calculation: Dict[str, Any]):
        """更新处罚计算结果"""
        self.data["penalty_calculation"].update(calculation)
    
    def _validate_case_info(self):
        """验证案件信息完整性"""
        self.validation_errors.clear()
        case_info = self.data["case_info"]
        
        required_fields = [
            ("case_type", "案件类型"),
            ("subject", "当事人"),
            ("occurrence_time", "发生时间"),
            ("location", "地点"),
        ]
        
        for field_name, field_label in required_fields:
            if not case_info.get(field_name):
                self.validation_errors.append({
                    "field": field_name,
                    "message": f"请补充{field_label}"
                })
    
    def get_validation_errors(self) -> List[Dict[str, str]]:
        """获取验证错误"""
        return self.validation_errors
    
    def is_case_info_valid(self) -> bool:
        """案件信息是否完整"""
        return len(self.validation_errors) == 0
    
    def get_missing_fields(self) -> List[str]:
        """获取缺失的字段"""
        return [error["field"] for error in self.validation_errors]
    
    def get_data(self) -> Dict[str, Any]:
        """获取所有数据"""
        return self.data
    
    def reset(self):
        """重置状态"""
        self.data = {
            "case_info": {},
            "law_retrieval": {},
            "case_comparison": {},
            "penalty_calculation": {}
        }
        self.validation_errors = []


# 全局案件分析状态
case_state = CaseAnalysisState()