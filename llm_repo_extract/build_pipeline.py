import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import time
import os

# 模拟大模型调用函数，实际使用时替换为API调用
def llm_chat(prompt, max_retries=3, retry_delay=1):
    """
    模拟LLM调用，返回固定响应。
    实际使用时，应替换为真实的大模型API调用。
    """
    # 模拟响应：对于prompt0，返回规划结果；对于prompt1，返回代码；对于prompt2，返回综合代码
    if "prompt0" in prompt:
        # 返回模拟的规划结果，包含子任务列表
        return """
属性分类: 计算agent
规划的子任务: 
1. 读取输入文件
2. 处理数据
3. 输出结果
"""
    elif "prompt1" in prompt:
        # 返回模拟的代码
        return "import pandas as pd\n# 模拟代码"
    elif "prompt2" in prompt:
        # 返回模拟的综合代码
        return """
文件1: main.py
import pandas as pd
import numpy as np

def main():
    data = pd.read_csv('input.csv')
    processed_data = process_data(data)
    save_results(processed_data)

if __name__ == "__main__":
    main()

文件2: utils.py
def process_data(data):
    # 数据处理逻辑
    return data

def save_results(data):
    data.to_csv('output.csv', index=False)
"""
    else:
        return "响应"

def load_json_index(json_file):
    """加载JSON索引文件"""
    with open(json_file, 'r') as f:
        data = json.load(f)
    return data

def flatten_nested_json(data, parent_path=""):
    """将嵌套的JSON结构扁平化为列表，保留层级信息"""
    flat_list = []
    
    for item in data:
        # 创建当前项的副本，避免修改原始数据
        flat_item = item.copy()
        
        # 更新路径
        if parent_path:
            if "path" in flat_item and flat_item["path"]:
                flat_item["path"] = os.path.join(parent_path, flat_item["path"])
            else:
                flat_item["path"] = parent_path
        
        # 添加到扁平列表
        flat_list.append(flat_item)
        
        # 递归处理子项
        if "children" in item and item["children"]:
            current_path = flat_item["path"] if "path" in flat_item else parent_path
            flat_list.extend(flatten_nested_json(item["children"], current_path))
    
    return flat_list

def get_top_k_similar(query, items, k=3, field="analysis"):
    """使用TF-IDF和余弦相似度找到与查询最相似的k个项"""
    if not items:
        return []
    
    # 提取文本字段
    texts = [item.get(field, "") for item in items]
    
    vectorizer = TfidfVectorizer().fit(texts + [query])
    vectors = vectorizer.transform(texts + [query])
    similarity = cosine_similarity(vectors[-1], vectors[:-1])
    top_k_indices = np.argsort(similarity[0])[-k:][::-1]
    return top_k_indices

def extract_subtasks(plan_response, max_retries=3, retry_delay=1):
    """从规划响应中提取子任务列表，支持重试机制"""
    for attempt in range(max_retries):
        try:
            # 尝试解析响应
            lines = plan_response.strip().split('\n')
            subtasks = []
            
            # 查找属性分类
            property_class = None
            for line in lines:
                if line.startswith("属性分类:"):
                    property_class = line.split(":", 1)[1].strip()
                    break
            
            # 查找子任务
            in_subtasks_section = False
            for line in lines:
                if "规划的子任务:" in line or "子任务:" in line:
                    in_subtasks_section = True
                    continue
                
                if in_subtasks_section and line.strip():
                    # 匹配数字开头的行
                    match = re.match(r'^\d+\.\s*(.+)', line.strip())
                    if match:
                        subtasks.append(match.group(1))
            
            # 验证解析结果
            if not subtasks:
                raise ValueError("未找到子任务")
                
            return property_class, subtasks
            
        except Exception as e:
            print(f"解析尝试 {attempt + 1} 失败: {e}")
            if attempt < max_retries - 1:
                print(f"等待 {retry_delay} 秒后重试...")
                time.sleep(retry_delay)
            else:
                print("达到最大重试次数，解析失败")
                raise
    
    return None, []

def find_code_snippets_for_task(task, flat_data, k=3):
    """为特定任务找到最相关的代码片段"""
    # 获取最相关的项
    indices = get_top_k_similar(task, flat_data, k=k, field="analysis")
    
    code_snippets = []
    for idx in indices:
        item = flat_data[idx]
        path = item.get("path", "")
        analysis = item.get("analysis", "")
        
        # 尝试读取代码文件
        code_content = ""
        if path and os.path.exists(path):
            try:
                with open(path, 'r') as f:
                    code_content = f.read()
            except Exception as e:
                print(f"读取文件 {path} 失败: {e}")
        
        # 添加到代码片段列表
        code_snippets.append({
            "path": path,
            "analysis": analysis,
            "code": code_content
        })
    
    return code_snippets

def main(question, k=3):
    # 加载JSON索引
    json_file = "agent_index.json"
    data = load_json_index(json_file)
    
    # 扁平化嵌套结构
    flat_data = flatten_nested_json(data)
    print(f"扁平化后共 {len(flat_data)} 个项目")
    
    # 提取所有分析文本
    analyses = [item.get("analysis", "") for item in flat_data]
    
    # 步骤1: 检索最相似的k个analysis
    top_k_indices = get_top_k_similar(question, flat_data, k, field="analysis")
    top_items = [flat_data[i] for i in top_k_indices]
    top_analyses = [item.get("analysis", "") for item in top_items]

    # 构建prompt0 - 明确指定输出格式
    context = "\n".join(top_analyses)
    prompt0 = f"""prompt0:
根据以下agent的分析记录和用户问题，进行agent的属性分类和规划子任务。

分析记录:
{context}

用户问题: {question}

请按照以下格式输出：
属性分类: <分类结果>
规划的子任务: 
1. <第一个子任务描述>
2. <第二个子任务描述>
...
"""
    # 调用大模型得到规划
    plan_response = llm_chat(prompt0)
    print("规划响应:\n", plan_response)

    # 提取子任务（带重试机制）
    try:
        property_class, subtasks = extract_subtasks(plan_response, max_retries=3)
        print(f"属性分类: {property_class}")
        print("提取的子任务:", subtasks)
    except Exception as e:
        print(f"解析规划响应失败: {e}")
        return

    # 用于存储每个子任务的代码和相关信息
    task_results = []
    
    for i, task in enumerate(subtasks, 1):
        print(f"\n处理子任务 {i}: {task}")
        
        # 为子任务找到最相关的代码片段
        code_snippets = find_code_snippets_for_task(task, flat_data, k=2)
        
        # 构建代码片段上下文
        snippets_context = ""
        for j, snippet in enumerate(code_snippets, 1):
            snippets_context += f"\n代码片段 {j} (来自 {snippet['path']}):\n{snippet['code']}\n"
            snippets_context += f"相关分析: {snippet['analysis']}\n"
        
        # 构建prompt1 - 明确指定输出格式
        prompt1 = f"""prompt1:
请完成以下子任务: {task}

参考以下相关代码片段和分析:

{snippets_context}

请编写完成子任务的Python代码，只输出代码，不要额外解释。
"""
        # 调用大模型生成代码
        code_response = llm_chat(prompt1)
        task_results.append({
            "task": task,
            "code": code_response,
            "snippets": code_snippets
        })
        print(f"子任务 '{task}' 的生成代码:\n{code_response}\n")

    # 步骤3: 综合所有子任务的代码
    print("\n开始综合所有子任务的代码...")
    
    # 构建综合prompt
    tasks_context = ""
    for i, result in enumerate(task_results, 1):
        tasks_context += f"子任务 {i}: {result['task']}\n"
        tasks_context += f"代码:\n{result['code']}\n\n"
    
    prompt2 = f"""prompt2:
根据以下用户问题和各个子任务的实现代码，生成一个完整的、分文件组织的项目代码。

用户问题: {question}

各个子任务的实现:
{tasks_context}

请生成完整的项目代码，按照功能分文件组织。每个文件的开头用注释标明文件名，文件之间用三个换行符分隔。

输出格式示例:
# 文件: main.py
import ...
代码内容...


# 文件: utils.py
import ...
代码内容...
"""
    
    # 调用大模型生成综合代码
    final_code = llm_chat(prompt2)
    print("最终生成的综合代码:\n", final_code)
    
    # 保存最终代码到文件
    try:
        # 解析最终代码并保存到相应文件
        files = re.split(r'\n{3,}', final_code)
        for file_content in files:
            # 提取文件名
            filename_match = re.search(r'#\s*文件:\s*([^\n]+)', file_content)
            if filename_match:
                filename = filename_match.group(1).strip()
                # 提取纯代码内容（去掉文件名行）
                code_start = file_content.find('\n', filename_match.end()) + 1
                code = file_content[code_start:].strip()
                
                # 创建目录（如果需要）
                os.makedirs(os.path.dirname(filename), exist_ok=True)
                
                # 保存文件
                with open(filename, 'w') as f:
                    f.write(code)
                print(f"已保存文件: {filename}")
            else:
                print("无法解析文件内容:", file_content[:100] + "...")
    except Exception as e:
        print(f"保存文件时出错: {e}")

if __name__ == "__main__":
    question = "如何实现一个计算agent？"  # 示例问题
    main(question, k=3)