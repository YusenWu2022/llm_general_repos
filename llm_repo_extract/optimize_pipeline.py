import json
import re
import time
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import ast
import langgraph
from langgraph.models import BaseModel, ChatModel  # 假设的langgraph模型

# 配置参数
CONFIG = {
    "score_threshold": 0.2,  # 评分下滑阈值
    "max_retries": 3,        # 最大重试次数
    "retry_delay": 2,        # 重试延迟(秒)
    "debug_file": "debug.json",  # 调试记录文件
    "system_file": "system_design.json"  # 系统设计文件
}

class MultiAgentMonitor:
    def __init__(self, llm_client):
        self.llm = llm_client
        self.debug_history = self.load_debug_history()
        self.system_design = self.load_system_design()
        
    def load_debug_history(self):
        """加载调试历史记录"""
        try:
            with open(CONFIG["debug_file"], 'r') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return []
            
    def load_system_design(self):
        """加载系统设计"""
        try:
            with open(CONFIG["system_file"], 'r') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return {"version": "1.0", "components": []}
            
    def save_debug_history(self):
        """保存调试历史记录"""
        with open(CONFIG["debug_file"], 'w') as f:
            json.dump(self.debug_history, f, indent=2)
            
    def save_system_design(self):
        """保存系统设计"""
        with open(CONFIG["system_file"], 'w') as f:
            json.dump(self.system_design, f, indent=2)
            
    def run_system(self, input_data):
        """运行多智能体系统并返回评分"""
        # 这里使用langgraph运行系统
        # 实际实现会根据具体的多智能体系统设计
        try:
            # 模拟系统运行
            graph = langgraph.Graph.from_json(self.system_design)
            result = graph.run(input_data)
            
            # 模拟评分计算
            score = self.calculate_score(result, input_data)
            return result, score
        except Exception as e:
            print(f"系统运行错误: {e}")
            return None, 0.0
            
    def calculate_score(self, result, input_data):
        """计算系统评分"""
        # 实际实现会根据具体评分标准
        # 这里使用简单模拟
        return np.random.uniform(0.7, 1.0)  # 模拟评分
    
    def monitor_loop(self, input_stream):
        """监控循环，持续运行系统并监测性能"""
        baseline_score = None
        consecutive_low_scores = 0
        
        for input_data in input_stream:
            result, score = self.run_system(input_data)
            
            print(f"输入: {input_data}, 输出: {result}, 评分: {score:.3f}")
            
            # 检测评分下滑
            if baseline_score is None:
                baseline_score = score
            elif score < baseline_score - CONFIG["score_threshold"]:
                consecutive_low_scores += 1
                print(f"检测到评分下滑! 连续低分次数: {consecutive_low_scores}")
                
                # 连续多次低分才触发分析，避免误报
                if consecutive_low_scores >= 2:
                    print("触发系统分析...")
                    self.analyze_and_fix(input_data, result, score, baseline_score)
                    consecutive_low_scores = 0
                    # 更新基线分数
                    baseline_score = score
            else:
                consecutive_low_scores = 0
                baseline_score = score  # 更新基线分数
                
            time.sleep(1)  # 模拟处理间隔
            
    def analyze_and_fix(self, input_data, output_data, current_score, baseline_score):
        """分析和修复系统问题"""
        # 从调试历史中检索相似案例
        similar_cases = self.retrieve_similar_cases(input_data, output_data, current_score)
        
        # 构建分析prompt
        prompt = self.build_analysis_prompt(
            input_data, output_data, current_score, baseline_score, similar_cases
        )
        
        # 调用大模型进行分析
        analysis_result = self.call_llm_with_retry(prompt, "analysis")
        
        # 解析分析结果
        issue_type, adjustment_level = self.parse_analysis_result(analysis_result)
        
        print(f"分析结果: 问题类型={issue_type}, 调整级别={adjustment_level}")
        
        # 根据分析结果进行修复
        if adjustment_level == "structural":
            # 结构性调整，递归向上查找调整点
            self.recursive_adjust(issue_type, input_data, output_data, 
                                 current_score, baseline_score, analysis_result)
        else:
            # 子任务内部调整
            self.adjust_subtask(issue_type, input_data, output_data, 
                               current_score, baseline_score, analysis_result)
    
    def retrieve_similar_cases(self, input_data, output_data, score):
        """从调试历史中检索相似案例"""
        if not self.debug_history:
            return []
            
        # 提取关键词用于检索
        keywords = self.extract_keywords(f"{input_data} {output_data}")
        
        # 计算相似度
        cases_texts = [f"{case['input']} {case['output']} {case['issue_type']}" 
                      for case in self.debug_history]
        cases_texts.append(keywords)
        
        vectorizer = TfidfVectorizer().fit(cases_texts)
        vectors = vectorizer.transform(cases_texts)
        similarity = cosine_similarity(vectors[-1], vectors[:-1])
        
        # 获取最相似的3个案例
        top_indices = np.argsort(similarity[0])[-3:][::-1]
        return [self.debug_history[i] for i in top_indices]
    
    def extract_keywords(self, text):
        """从文本中提取关键词"""
        # 简单实现，实际可以使用更复杂的关键词提取算法
        words = re.findall(r'\b[a-zA-Z]{4,}\b', text)
        return " ".join(words[:10])  # 返回前10个关键词
    
    def build_analysis_prompt(self, input_data, output_data, current_score, 
                             baseline_score, similar_cases):
        """构建分析prompt"""
        # 格式化相似案例
        cases_text = ""
        for i, case in enumerate(similar_cases):
            cases_text += f"\n案例 {i+1}:\n"
            cases_text += f"输入: {case['input']}\n"
            cases_text += f"输出: {case['output']}\n"
            cases_text += f"问题类型: {case['issue_type']}\n"
            cases_text += f"调整级别: {case['adjustment_level']}\n"
            cases_text += f"修正方案: {case['fix_description']}\n"
        
        # 当前系统设计信息
        design_info = json.dumps(self.system_design, indent=2)
        
        prompt = f"""
请分析以下多智能体系统的性能问题：

当前输入: {input_data}
当前输出: {output_data}
当前评分: {current_score}
基线评分: {baseline_score}
评分变化: {current_score - baseline_score:.3f}

系统设计:
{design_info}

历史相似案例:
{cases_text}

请按照以下格式输出分析结果：
问题类型: <environment_change|system_defect>
调整级别: <structural|internal>
原因分析: <详细的原因分析>

说明:
- 问题类型: 
  * environment_change: 环境变化导致的问题
  * system_defect: 系统自身缺陷导致的问题
- 调整级别:
  * structural: 需要结构性调整（向上递归）
  * internal: 只需要当前子任务内部调整
"""
        return prompt
    
    def call_llm_with_retry(self, prompt, prompt_type, max_retries=CONFIG["max_retries"]):
        """带重试机制调用大模型"""
        for attempt in range(max_retries):
            try:
                # 实际调用大模型API
                response = self.llm.chat(prompt)
                
                # 验证响应格式
                if prompt_type == "analysis":
                    self.validate_analysis_response(response)
                
                return response
            except Exception as e:
                print(f"LLM调用尝试 {attempt+1} 失败: {e}")
                if attempt < max_retries - 1:
                    time.sleep(CONFIG["retry_delay"])
                else:
                    raise Exception(f"LLM调用失败，达到最大重试次数: {max_retries}")
    
    def validate_analysis_response(self, response):
        """验证分析响应格式"""
        required_fields = ["问题类型", "调整级别", "原因分析"]
        for field in required_fields:
            if field not in response:
                raise ValueError(f"响应缺少必要字段: {field}")
                
        issue_type = response["问题类型"]
        if issue_type not in ["environment_change", "system_defect"]:
            raise ValueError(f"无效的问题类型: {issue_type}")
            
        adjustment_level = response["调整级别"]
        if adjustment_level not in ["structural", "internal"]:
            raise ValueError(f"无效的调整级别: {adjustment_level}")
    
    def parse_analysis_result(self, response):
        """解析分析结果"""
        try:
            # 假设response是字典格式
            issue_type = response.get("问题类型", "")
            adjustment_level = response.get("调整级别", "")
            reason = response.get("原因分析", "")
            
            return issue_type, adjustment_level, reason
        except Exception as e:
            print(f"解析分析结果失败: {e}")
            # 默认返回
            return "system_defect", "internal", "解析失败"
    
    def recursive_adjust(self, issue_type, input_data, output_data, 
                        current_score, baseline_score, analysis_result, level=0):
        """递归向上调整系统设计"""
        print(f"在层级 {level} 进行结构性调整...")
        
        # 获取当前层级的组件信息
        current_component = self.get_component_at_level(level)
        
        # 构建调整prompt
        prompt = self.build_adjustment_prompt(
            issue_type, input_data, output_data, current_score, 
            baseline_score, analysis_result, current_component, level, "structural"
        )
        
        # 调用大模型生成调整方案
        adjustment = self.call_llm_with_retry(prompt, "adjustment")
        
        # 解析和应用调整
        fix_description = self.apply_structural_adjustment(adjustment, level)
        
        # 记录调试信息
        self.record_debug_entry(
            input_data, output_data, current_score, baseline_score,
            issue_type, "structural", level, fix_description, analysis_result
        )
        
        # 保存更新后的系统设计
        self.save_system_design()
        
        print(f"层级 {level} 的结构性调整完成")
    
    def adjust_subtask(self, issue_type, input_data, output_data, 
                      current_score, baseline_score, analysis_result):
        """调整子任务内部实现"""
        print("进行子任务内部调整...")
        
        # 识别需要调整的子任务
        subtask_id = self.identify_problematic_subtask(input_data, output_data)
        
        # 获取子任务当前实现
        subtask = self.get_subtask(subtask_id)
        
        # 构建调整prompt
        prompt = self.build_adjustment_prompt(
            issue_type, input_data, output_data, current_score, 
            baseline_score, analysis_result, subtask, 0, "internal"
        )
        
        # 调用大模型生成调整方案
        adjustment = self.call_llm_with_retry(prompt, "adjustment")
        
        # 解析和应用调整
        fix_description = self.apply_internal_adjustment(adjustment, subtask_id)
        
        # 记录调试信息
        self.record_debug_entry(
            input_data, output_data, current_score, baseline_score,
            issue_type, "internal", subtask_id, fix_description, analysis_result
        )
        
        # 保存更新后的系统设计
        self.save_system_design()
        
        print("子任务内部调整完成")
    
    def get_component_at_level(self, level):
        """获取指定层级的组件"""
        # 实际实现会根据系统设计结构
        # 这里返回模拟数据
        return {
            "id": f"component_{level}",
            "type": "module",
            "description": f"Level {level} component",
            "implementation": "模拟实现代码"
        }
    
    def get_subtask(self, subtask_id):
        """获取子任务信息"""
        # 实际实现会根据系统设计结构
        # 这里返回模拟数据
        return {
            "id": subtask_id,
            "type": "subtask",
            "description": f"Subtask {subtask_id}",
            "implementation": "模拟实现代码"
        }
    
    def identify_problematic_subtask(self, input_data, output_data):
        """识别有问题的子任务"""
        # 实际实现会分析执行轨迹来确定问题子任务
        # 这里返回模拟ID
        return "subtask_1"
    
    def build_adjustment_prompt(self, issue_type, input_data, output_data, 
                               current_score, baseline_score, analysis_result, 
                               component, level, adjustment_type):
        """构建调整prompt"""
        prompt = f"""
请根据以下分析结果为多智能体系统生成调整方案：

问题类型: {issue_type}
调整级别: {adjustment_type}
原因分析: {analysis_result}

输入: {input_data}
输出: {output_data}
当前评分: {current_score}
基线评分: {baseline_score}

需要调整的组件:
{json.dumps(component, indent=2)}

请按照以下格式输出调整方案：
调整描述: <调整的详细描述>
修改内容: <具体的修改内容，如代码、配置等>
影响范围: <此次调整的影响范围>

说明:
- 调整描述: 简要说明此次调整的目的和内容
- 修改内容: 具体的修改实现，如果是代码请提供完整代码
- 影响范围: 说明此次调整会影响系统的哪些部分
"""
        return prompt
    
    def apply_structural_adjustment(self, adjustment, level):
        """应用结构性调整"""
        try:
            # 解析调整方案
            description = adjustment.get("调整描述", "")
            changes = adjustment.get("修改内容", "")
            impact = adjustment.get("影响范围", "")
            
            # 实际应用调整到系统设计
            # 这里只是模拟
            print(f"应用结构性调整到层级 {level}: {description}")
            
            # 更新系统设计
            self.update_system_design(level, changes)
            
            return description
        except Exception as e:
            print(f"应用结构性调整失败: {e}")
            return f"调整失败: {str(e)}"
    
    def apply_internal_adjustment(self, adjustment, subtask_id):
        """应用内部调整"""
        try:
            # 解析调整方案
            description = adjustment.get("调整描述", "")
            changes = adjustment.get("修改内容", "")
            impact = adjustment.get("影响范围", "")
            
            # 实际应用调整到子任务
            # 这里只是模拟
            print(f"应用内部调整到子任务 {subtask_id}: {description}")
            
            # 更新子任务实现
            self.update_subtask_implementation(subtask_id, changes)
            
            return description
        except Exception as e:
            print(f"应用内部调整失败: {e}")
            return f"调整失败: {str(e)}"
    
    def update_system_design(self, level, changes):
        """更新系统设计"""
        # 实际实现会根据具体系统设计结构
        # 这里只是模拟
        print(f"更新层级 {level} 的系统设计")
    
    def update_subtask_implementation(self, subtask_id, changes):
        """更新子任务实现"""
        # 实际实现会根据具体系统设计结构
        # 这里只是模拟
        print(f"更新子任务 {subtask_id} 的实现")
    
    def record_debug_entry(self, input_data, output_data, current_score, 
                          baseline_score, issue_type, adjustment_level, 
                          adjustment_target, fix_description, analysis_result):
        """记录调试信息"""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "input": input_data,
            "output": output_data,
            "current_score": current_score,
            "baseline_score": baseline_score,
            "score_change": current_score - baseline_score,
            "issue_type": issue_type,
            "adjustment_level": adjustment_level,
            "adjustment_target": adjustment_target,
            "fix_description": fix_description,
            "analysis_result": analysis_result
        }
        
        self.debug_history.append(entry)
        self.save_debug_history()
        
        print(f"已记录调试信息: {entry['timestamp']}")


# 模拟LLM客户端
class MockLLMClient:
    def chat(self, prompt):
        """模拟LLM响应"""
        # 根据prompt内容返回不同的模拟响应
        if "分析结果" in prompt:
            return {
                "问题类型": "system_defect",
                "调整级别": "internal",
                "原因分析": "子任务处理逻辑存在缺陷，需要优化"
            }
        elif "调整方案" in prompt:
            return {
                "调整描述": "优化子任务处理逻辑",
                "修改内容": "改进后的代码实现",
                "影响范围": "仅影响当前子任务"
            }
        else:
            return {"response": "默认响应"}


# 主函数
def main():
    # 初始化LLM客户端（实际使用时替换为真实客户端）
    llm_client = MockLLMClient()
    
    # 创建监控器
    monitor = MultiAgentMonitor(llm_client)
    
    # 模拟输入流
    input_stream = [
        "任务1",
        "任务2",
        "任务3",
        "任务4",
        "任务5"
    ]
    
    # 开始监控
    try:
        monitor.monitor_loop(input_stream)
    except KeyboardInterrupt:
        print("监控已停止")
    except Exception as e:
        print(f"监控出错: {e}")


if __name__ == "__main__":
    main()