import ast
import os
import glob
from collections import defaultdict
from typing import Dict, List, Set, Tuple
import networkx as nx

class FitnessCalculator:
    def __init__(self):
        self.api_call_counter = defaultdict(int)
        
    def extract_py_files(self, directory: str) -> List[str]:
        """递归提取目录中的所有Python文件"""
        py_files = []
        for root, dirs, files in os.walk(directory):
            for file in files:
                if file.endswith('.py'):
                    py_files.append(os.path.join(root, file))
        return py_files
    
    def parse_python_file(self, file_path: str) -> ast.AST:
        """解析Python文件为AST"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            return ast.parse(content)
        except (SyntaxError, UnicodeDecodeError) as e:
            # 对于无法解析的文件，返回空AST
            return ast.parse("")
    
    def extract_api_calls(self, node: ast.AST) -> List[Tuple[str, Tuple]]:
        """提取AST中的API调用，返回(API名称, 参数签名)元组列表"""
        api_calls = []
        
        class APIVisitor(ast.NodeVisitor):
            def visit_Call(self, node):
                # 提取API名称
                api_name = self.get_api_name(node.func)
                if api_name:
                    # 提取参数签名（简化版：只考虑参数数量和一些基本特征）
                    arg_signature = self.get_arg_signature(node)
                    api_calls.append((api_name, arg_signature))
                self.generic_visit(node)
            
            def get_api_name(self, func_node) -> str:
                """提取完整的API名称"""
                if isinstance(func_node, ast.Name):
                    return func_node.id
                elif isinstance(func_node, ast.Attribute):
                    # 处理形如 module.function 的调用
                    module_part = self.get_api_name(func_node.value)
                    if module_part:
                        return f"{module_part}.{func_node.attr}"
                    return func_node.attr
                elif isinstance(func_node, ast.Call):
                    # 处理函数返回函数的情况
                    return "callable_return"
                return "unknown"
            
            def get_arg_signature(self, node) -> Tuple:
                """获取参数签名，用于检测重复调用"""
                signature = []
                # 参数数量
                signature.append(len(node.args))
                signature.append(len([k for k in node.keywords if k.arg is not None]))
                
                # 简单分析参数类型（简化版）
                for arg in node.args:
                    signature.append(self.get_arg_type(arg))
                
                return tuple(signature)
            
            def get_arg_type(self, node) -> str:
                """获取参数类型简化的表示"""
                if isinstance(node, ast.Constant):
                    return type(node.value).__name__
                elif isinstance(node, ast.Name):
                    return f"name:{node.id}"
                elif isinstance(node, ast.Call):
                    return "call"
                elif isinstance(node, ast.Attribute):
                    return "attribute"
                else:
                    return type(node).__name__
        
        visitor = APIVisitor()
        visitor.visit(node)
        return api_calls
    
    def build_dataflow_graph(self, node: ast.AST) -> nx.DiGraph:
        """构建数据流图并计算深度"""
        graph = nx.DiGraph()
        variable_defs = {}  # 变量定义到节点的映射
        
        class DataFlowVisitor(ast.NodeVisitor):
            def __init__(self):
                self.current_chain = []
                self.node_counter = 0
            
            def new_node(self, label=""):
                """创建新节点"""
                node_id = self.node_counter
                self.node_counter += 1
                graph.add_node(node_id, label=label)
                return node_id
            
            def visit_Assign(self, node):
                """处理赋值语句"""
                target_node = self.new_node("assign")
                self.current_chain.append(target_node)
                
                # 先访问值（右侧）
                self.visit(node.value)
                
                # 处理目标（左侧）
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        # 记录变量定义
                        prev_def = variable_defs.get(target.id)
                        if prev_def is not None:
                            # 添加数据流边
                            graph.add_edge(prev_def, target_node)
                        variable_defs[target.id] = target_node
                
                if self.current_chain:
                    self.current_chain.pop()
                
            def visit_Call(self, node):
                """处理函数调用"""
                call_node = self.new_node("call")
                if self.current_chain:
                    # 连接到当前链的最后一个节点
                    graph.add_edge(self.current_chain[-1], call_node)
                self.current_chain.append(call_node)
                
                # 访问参数（可能包含变量引用）
                for arg in node.args:
                    self.visit(arg)
                
                self.generic_visit(node)
                self.current_chain.pop()
            
            def visit_Name(self, node):
                """处理变量引用"""
                if isinstance(node.ctx, ast.Load):
                    def_node = variable_defs.get(node.id)
                    if def_node is not None and self.current_chain:
                        # 添加数据依赖边
                        graph.add_edge(def_node, self.current_chain[-1])
        
        visitor = DataFlowVisitor()
        visitor.visit(node)
        return graph
    
    def calculate_graph_depth(self, graph: nx.DiGraph) -> int:
        """计算有向无环图的最大深度"""
        if len(graph) == 0:
            return 0
        
        # 找到所有入度为0的节点（起始节点）
        start_nodes = [node for node in graph.nodes() if graph.in_degree(node) == 0]
        
        if not start_nodes:
            # 如果没有起始节点（比如有环），选择所有节点
            start_nodes = list(graph.nodes())
        
        max_depth = 0
        for start_node in start_nodes:
            # 计算从该节点出发的最长路径
            try:
                paths = nx.single_source_shortest_path_length(graph, start_node)
                if paths:
                    current_max = max(paths.values())
                    max_depth = max(max_depth, current_max)
            except (nx.NetworkXError, nx.NodeNotFound):
                continue
        
        return max_depth
    
    def calculate_fitness_for_file(self, file_path: str) -> Dict:
        """计算单个文件的适应度得分"""
        try:
            tree = self.parse_python_file(file_path)
            if not tree.body:
                return {'D': 0, 'U': 0, 'R': 0, 'fitness': 0}
            
            # 1. 计算数据流图深度 (D)
            dataflow_graph = self.build_dataflow_graph(tree)
            D = self.calculate_graph_depth(dataflow_graph)
            
            # 2. 提取API调用并计算U和R
            api_calls = self.extract_api_calls(tree)
            
            # 统计唯一API调用
            unique_apis = set()
            api_call_signatures = defaultdict(int)
            
            for api_name, signature in api_calls:
                call_id = f"{api_name}{signature}"
                unique_apis.add(api_name)
                api_call_signatures[call_id] += 1
            
            U = len(unique_apis)  # 唯一API数量
            
            # 计算重复调用惩罚 (R)
            R = 0
            for call_id, count in api_call_signatures.items():
                if count > 1:
                    R += (count - 1)  # 惩罚重复次数-1
            
            # 计算最终适应度得分
            fitness_score = D + U - R
            
            return {
                'D': D,
                'U': U, 
                'R': R,
                'fitness': fitness_score,
                'api_calls_count': len(api_calls),
                'unique_api_calls': list(unique_apis)
            }
            
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            return {'D': 0, 'U': 0, 'R': 0, 'fitness': 0}
    
    def calculate_directory_fitness(self, directory: str) -> Dict:
        """计算目录中所有Python文件的适应度得分"""
        py_files = self.extract_py_files(directory)
        total_results = {
            'total_files': len(py_files),
            'total_fitness': 0,
            'average_fitness': 0,
            'file_details': [],
            'summary': {
                'max_D': 0, 'max_U': 0, 'max_R': 0, 'max_fitness': 0,
                'avg_D': 0, 'avg_U': 0, 'avg_R': 0, 'avg_fitness': 0
            }
        }
        
        if not py_files:
            return total_results
        
        sum_D, sum_U, sum_R, sum_fitness = 0, 0, 0, 0
        
        for file_path in py_files:
            result = self.calculate_fitness_for_file(file_path)
            result['file_path'] = file_path
            
            total_results['file_details'].append(result)
            total_results['total_fitness'] += result['fitness']
            
            # 更新最大值
            total_results['summary']['max_D'] = max(total_results['summary']['max_D'], result['D'])
            total_results['summary']['max_U'] = max(total_results['summary']['max_U'], result['U'])
            total_results['summary']['max_R'] = max(total_results['summary']['max_R'], result['R'])
            total_results['summary']['max_fitness'] = max(total_results['summary']['max_fitness'], result['fitness'])
            
            # 累加用于计算平均值
            sum_D += result['D']
            sum_U += result['U']
            sum_R += result['R']
            sum_fitness += result['fitness']
        
        # 计算平均值
        n = len(py_files)
        total_results['summary']['avg_D'] = sum_D / n
        total_results['summary']['avg_U'] = sum_U / n  
        total_results['summary']['avg_R'] = sum_R / n
        total_results['summary']['avg_fitness'] = sum_fitness / n
        total_results['average_fitness'] = sum_fitness / n
        
        return total_results

def calculate_fitness_score(directory: str) -> float:
    """
    主要接口函数：计算目录中所有Python文件的适应度得分
    
    Args:
        directory: Python程序所在目录路径
        
    Returns:
        float: 所有文件的平均适应度得分
    """
    calculator = FitnessCalculator()
    results = calculator.calculate_directory_fitness(directory)
    return results['average_fitness']

# 使用示例
if __name__ == "__main__":

    directory_path = "/path/to/work/2025/DLF/get_valid_rate_parrtition/no_param/valid/"
    
    calculator = FitnessCalculator()
    results = calculator.calculate_directory_fitness(directory_path)
    
    print(f"分析完成！共处理 {results['total_files']} 个Python文件")
    print(f"平均适应度得分: {results['average_fitness']:.2f}")
    print(f"\n详细统计:")
    print(f"最大数据流图深度 (D): {results['summary']['max_D']}")
    print(f"最大唯一API数 (U): {results['summary']['max_U']}") 
    print(f"最大重复惩罚 (R): {results['summary']['max_R']}")
    print(f"最大适应度得分: {results['summary']['max_fitness']}")
    
    print(f"\n平均值:")
    print(f"平均数据流图深度: {results['summary']['avg_D']:.2f}")
    print(f"平均唯一API数: {results['summary']['avg_U']:.2f}")
    print(f"平均重复惩罚: {results['summary']['avg_R']:.2f}")
    
    # 显示得分最高的文件
    if results['file_details']:
        best_file = max(results['file_details'], key=lambda x: x['fitness'])
        print(f"\n得分最高的文件: {best_file['file_path']}")
        print(f"得分: D={best_file['D']}, U={best_file['U']}, R={best_file['R']}, Fitness={best_file['fitness']}")