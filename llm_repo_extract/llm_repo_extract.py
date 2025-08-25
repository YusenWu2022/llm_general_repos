import os
import json
import subprocess
import fnmatch
from pathlib import Path
from typing import Dict, List, Any, Optional

import shutil
import subprocess
import time
import os
from pathlib import Path

# 0. 定义大模型问答函数
def llm_chat(prompt: str) -> str:
    """
    调用大模型API进行问答
    实际使用时需要替换为真实的大模型API调用
    """
    # 这里使用伪代码，实际应用中需要替换为真实的大模型API调用
    # 例如使用OpenAI API:
    # import openai
    # response = openai.ChatCompletion.create(
    #     model="gpt-4",
    #     messages=[{"role": "user", "content": prompt}]
    # )
    # return response.choices[0].message.content
    
    # 模拟返回
    print(f"正在处理prompt，长度: {len(prompt)}")
    return f"模拟响应: 已处理长度为{len(prompt)}的prompt"

# 1. 克隆GitHub仓库到本地
def clone_repository_with_retry(repo_url, target_dir, max_attempts=5):
    """
    克隆Git仓库，如果目录已存在则删除后重新克隆，并具有重试机制
    
    Args:
        repo_url (str): Git仓库URL
        target_dir (str): 目标目录路径
        max_attempts (int): 最大重试次数，默认为5
    
    Returns:
        bool: 克隆是否成功
    """
    # 确保目标目录的父目录存在
    target_path = Path(target_dir)
    parent_dir = target_path.parent
    parent_dir.mkdir(parents=True, exist_ok=True)
    
    # 如果目标目录已存在，则删除它
    if target_path.exists():
        try:
            shutil.rmtree(target_path)
            print(f"已删除现有目录: {target_dir}")
        except Exception as e:
            print(f"删除目录时出错: {e}")
            return False
    
    # 尝试克隆仓库，最多重试max_attempts次
    for attempt in range(1, max_attempts + 1):
        try:
            print(f"尝试克隆仓库 (尝试 {attempt}/{max_attempts})...")
            result = subprocess.run(
                ["git", "clone", repo_url, target_dir],
                check=True,
                capture_output=True,
                text=True,
                timeout=300  # 5分钟超时
            )
            print("克隆成功!")
            return True
        except subprocess.CalledProcessError as e:
            print(f"克隆失败 (尝试 {attempt}/{max_attempts}): {e}")
            if attempt < max_attempts:
                wait_time = 2 ** attempt  # 指数退避策略
                print(f"等待 {wait_time} 秒后重试...")
                time.sleep(wait_time)
            else:
                print("已达到最大重试次数，克隆失败")
                return False
        except subprocess.TimeoutExpired:
            print(f"克隆超时 (尝试 {attempt}/{max_attempts})")
            if attempt < max_attempts:
                wait_time = 2 ** attempt
                print(f"等待 {wait_time} 秒后重试...")
                time.sleep(wait_time)
            else:
                print("已达到最大重试次数，克隆失败")
                return False
        except Exception as e:
            print(f"克隆过程中发生未知错误: {e}")
            return False
    
    return False

# 查找所有Python文件
def find_python_files(directory: str) -> List[str]:
    """递归查找目录中的所有Python文件"""
    python_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if fnmatch.fnmatch(file, "*.py"):
                python_files.append(os.path.join(root, file))
    return python_files

# 读取文件内容
def read_file_content(file_path: str) -> str:
    """读取文件内容"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        print(f"读取文件失败 {file_path}: {str(e)}")
        return ""

# 分析单个Python文件
def analyze_python_file(file_path: str, rel_path: str) -> Dict[str, Any]:
    """分析单个Python文件并返回大模型的总结"""
    content = read_file_content(file_path)
    if not content:
        return {}
    
    prompt = f"""
请分析以下Python代码文件，提供以下信息:
1. 本文件的主要作用
2. 本文件中类和函数的名称、功能
3. 子项目或模块结构
4. 类/函数等之间的相互关联及关联含义
5. 使用到的具体技术/方法/框架

文件路径: {rel_path}
代码内容: {content}

请以JSON格式返回分析结果，包含以下字段:
- summary: 文件主要作用
- classes: 类信息列表，每个类包含name, purpose, methods字段
- functions: 函数信息列表，每个函数包含name, purpose字段
- dependencies: 依赖的其他模块/类/函数
- technologies: 使用的技术/框架/方法
"""
    
    response = llm_chat(prompt)
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        print(f"大模型返回的不是有效JSON: {response}")
        return {"raw_response": response}

# 分析目录
def analyze_directory(dir_path: str, rel_path: str, file_analyses: List[Dict]) -> Dict[str, Any]:
    """分析整个目录并返回大模型的总结"""
    if not file_analyses:
        return {}
    
    # 准备合并所有文件分析的提示
    analyses_text = "\n\n".join([
        f"文件: {analysis.get('file_path', '未知')}\n分析结果: {json.dumps(analysis, ensure_ascii=False)}"
        for analysis in file_analyses
    ])
    
    prompt = f"""
请综合分析以下目录中的多个Python文件，提供整体总结:

目录路径: {rel_path}

各文件分析结果:
{analyses_text}

请以JSON格式返回整体分析结果，包含以下字段:
- summary: 目录整体主要作用
- main_classes: 主要类信息
- main_functions: 主要函数信息
- architecture: 项目结构描述
- technologies: 使用的技术/框架/方法
- dependencies: 模块间依赖关系
"""
    
    response = llm_chat(prompt)
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        print(f"大模型返回的不是有效JSON: {response}")
        return {"raw_response": response}

# 递归分析仓库
def analyze_repo_recursive(current_path: str, repo_root: str, output_path: str) -> Dict[str, Any]:
    """递归分析仓库目录结构"""
    results = {}
    
    # 获取当前目录下的所有条目
    entries = [os.path.join(current_path, entry) for entry in os.listdir(current_path)]
    
    # 分离文件和目录
    files = [entry for entry in entries if os.path.isfile(entry)]
    dirs = [entry for entry in entries if os.path.isdir(entry)]
    
    # 分析当前目录下的Python文件
    python_files = [f for f in files if f.endswith('.py')]
    file_analyses = []
    
    for file_path in python_files:
        rel_path = os.path.relpath(file_path, repo_root)
        print(f"分析文件: {rel_path}")
        analysis = analyze_python_file(file_path, rel_path)
        analysis['file_path'] = rel_path
        file_analyses.append(analysis)
    
    # 递归分析子目录
    dir_analyses = {}
    for dir_path in dirs:
        # 跳过.git目录
        if os.path.basename(dir_path) == '.git':
            continue
            
        rel_path = os.path.relpath(dir_path, repo_root)
        dir_analysis = analyze_repo_recursive(dir_path, repo_root, output_path)
        if dir_analysis:
            dir_analyses[rel_path] = dir_analysis
    
    # 如果有文件或子目录分析结果，分析当前目录
    current_analysis = {}
    if file_analyses or dir_analyses:
        rel_path = os.path.relpath(current_path, repo_root)
        if rel_path == '.':
            rel_path = "根目录"
        
        # 合并当前目录下的文件分析和子目录分析
        all_analyses = file_analyses + list(dir_analyses.values())
        current_analysis = analyze_directory(current_path, rel_path, all_analyses)
        current_analysis['file_analyses'] = file_analyses
        current_analysis['subdir_analyses'] = dir_analyses
    
    # 如果是根目录，保存结果
    if current_path == repo_root and current_analysis:
        save_result(output_path, repo_root, current_analysis)
    
    return current_analysis

# 保存结果到JSON文件
def save_result(output_path: str, repo_path: str, analysis: Dict[str, Any]):
    """保存分析结果到JSON文件"""
    result = {
        "repo_path": repo_path,
        "extracted_info": analysis
    }
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 写入JSON文件
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"分析结果已保存到: {output_path}")

# 主函数
def main():
    # 配置参数
    repo_url = "https://github.com/hyp1231/awesome-llm-powered-agent.git"  # 替换为实际的GitHub仓库URL
    local_path = "/root/pku/llm_repo_extract/repos/awesome-llm-powered-agent"  # 本地克隆路径
    output_path = "/root/pku/llm_repo_extract/extractions/analysis_result.json"  # 输出JSON文件路径
    
    # 1. 克隆仓库
    if not clone_repository_with_retry(repo_url, local_path):
        print("仓库克隆失败，程序退出")
        return
    
    # 2. 递归分析仓库
    print("开始分析仓库...")
    analysis = analyze_repo_recursive(local_path, local_path, output_path)
    
    # 3. 保存最终结果
    if analysis:
        save_result(output_path, repo_url, analysis)
        print("分析完成!")
    else:
        print("分析失败!")

if __name__ == "__main__":
    main()