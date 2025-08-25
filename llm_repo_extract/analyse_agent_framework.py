# 模板1：基于代码输入的提示词模板
CODE_ANALYSIS_TEMPLATE = """
你是一个AI系统分析专家，请分析以下代码实现的大模型智能体系统。根据提供的分析框架和要素，对每个要素设计的具体结构选择/类型选择进行分析，并以表格形式输出结果。

### 分析框架要素：
{framework_elements}

### 代码实现：
{code_input}

### 输出要求：
1. 创建一个表格，包含以下列：维度、子维度、选择/类型、说明
2. 对每个维度进行分析，确定其具体结构选择/类型选择
3. 对于需求分析、架构设计、组件开发和测试优化四个维度，需要具体到所用的框架函数方法名字等核心内容

请严格按照要求输出分析结果表格。
"""

# 模板2：基于repo总结的提示词模板
REPO_SUMMARY_TEMPLATE = """
你是一个AI系统分析专家，请基于以下对代码库的抽象总结，分析其实现的大模型智能体系统。根据提供的分析框架和要素，对每个要素设计的具体结构选择/类型选择进行分析，并以表格形式输出结果。

### 分析框架要素：
{framework_elements}

### 代码库总结：
{repo_summary}

### 输出要求：
1. 创建一个表格，包含以下列：维度、子维度、选择/类型、说明
2. 对每个维度进行分析，确定其具体结构选择/类型选择
3. 对于需求分析、架构设计、组件开发和测试优化四个维度，需要具体到所用的框架函数方法名字等核心内容

请严格按照要求输出分析结果表格。
"""

# 模板3：基于PDF论文的提示词模板
PDF_ANALYSIS_TEMPLATE = """
你是一个AI系统分析专家，请基于以下PDF论文内容，分析其描述的大模型智能体系统。根据提供的分析框架和要素，对每个要素设计的具体结构选择/类型选择进行分析，并以表格形式输出结果。

### 分析框架要素：
{framework_elements}

### PDF论文内容：
{pdf_content}

### 输出要求：
1. 创建一个表格，包含以下列：维度、子维度、选择/类型、说明
2. 对每个维度进行分析，确定其具体结构选择/类型选择
3. 对于需求分析、架构设计、组件开发和测试优化四个维度，需要具体到所用的核心方法或技术

请严格按照要求输出分析结果表格。
"""

# 分析框架要素（可作为常量使用）
FRAMEWORK_ELEMENTS = """
多智能体组分
在 LLM 多智能体协作系统中，智能体可以数学表示为 a={m,o,e,x,y}，其中：
模型 m：AI 模型，包括其架构（arch）、智能体的特定内存（mem）和可选的适配器（adp）。
目标 o：智能体的目标或任务，指导其在系统中的行为。
环境 e：智能体所处的环境或上下文，通常由上下文窗口中的令牌数量限制。
输入 x：智能体的输入感知，如文本或传感器数据。
输出 y：智能体的相应动作或输出，定义为 y=m(o,e,x)。

交互通道设计
- 基于角色分工的协作式架构
- 任务动态分解与分层控制架构
- 去中心化/分布式决策与演化架构

对应应用场景
复杂问题求解
  - 软件工程
  - 科学研究与发现
  - 高级问答与知识推理
交互式内容生成与创作
  - 多角色故事创作/剧本生成
  - 个性化教育与辅导
  - 游戏AI与虚拟伴侣
商业流程自动化与优化
  - 客户服务
  - 供应链管理与资源调度
  - 金融分析与投资决策
模拟与推演
  - 社会学实验与政策评估
  - 市场动态预测与策略制定

模型训练框架情况

通信设计
- 集中式结构
- 分布式结构
- 分层结构

动态架构
- 基于进展自动编排
- 根据事件指标进行响应

记忆检索和参考生成
- 多级关键词索引 - 检索场景近似/功能近似/代码近似

需求分析 
架构设计
组件开发
测试优化
"""

# 使用示例
def generate_code_analysis_prompt(code_input):
    """生成基于代码分析的提示词"""
    return CODE_ANALYSIS_TEMPLATE.format(
        framework_elements=FRAMEWORK_ELEMENTS,
        code_input=code_input
    )

def generate_repo_summary_prompt(repo_summary):
    """生成基于repo总结的提示词"""
    return REPO_SUMMARY_TEMPLATE.format(
        framework_elements=FRAMEWORK_ELEMENTS,
        repo_summary=repo_summary
    )

def generate_pdf_analysis_prompt(pdf_content):
    """生成基于PDF论文的提示词"""
    return PDF_ANALYSIS_TEMPLATE.format(
        framework_elements=FRAMEWORK_ELEMENTS,
        pdf_content=pdf_content
    )

# 示例使用
if __name__ == "__main__":
    # 示例代码输入
    sample_code = """
    from agno.agent import Agent
    from agno.models.openai import OpenAIChat
    
    class HealthRecommendationAgent:
        def __init__(self, api_key):
            self.agent = Agent(model=OpenAIChat(id="gpt-4", api_key=api_key))
        
        def get_recommendations(self, data):
            return self.agent.run(f"分析数据: {data}")
    """
    
    # 生成提示词
    prompt = generate_code_analysis_prompt(sample_code)
    print("代码分析提示词示例:")
    print(prompt)