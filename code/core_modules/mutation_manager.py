from mutation_algorithms import (
    mutate_int,
    mutate_float,
    mutate_str,
    mutate_bool,
    mutate_list,
    mutate_dict,
    mutate_tuple
)
import copy
from logger import logger
import param_guard

def get_mutation_algorithm(src_type, targ_type):
    """根据数据类型返回对应的变异算法。

    返回 None 表示该类型无有意义的变异，调用方应跳过该变异点：
      - NoneType（如 device=None）：无参数值，直接跳过参数变异；
      - 其他未支持类型（complex/bytes 等，极少出现）：安静跳过，
        不再按错误处理（原先 raise 导致日志刷 ERROR 且该点被丢弃）。
    """
    if "bool" in src_type:
        return mutate_bool
    elif "int" in src_type :
        return mutate_int
    elif "float" in src_type:
        return mutate_float
    elif "str" in src_type:
        return mutate_str
    elif "list" in src_type:
        return mutate_list
    elif "dict" in src_type:
        return mutate_dict
    elif "tuple" in src_type:
        return mutate_tuple
    else:
        return None

# def mutate_data(mutation_point):
#     """根据变异点数据进行变异"""
#     src = mutation_point['src']
#     src_type = str(mutation_point['src_type'])
#     targ_type = str(mutation_point['targ_type'])
    
#     # 获取对应的变异算法
#     mutation_algorithm = get_mutation_algorithm(src_type, targ_type)
    
#     # 进行变异
#     targs = mutation_algorithm(src, src)
#     mutation_points = []
#     # 更新变异点数据
#     for v in targs: # targs是目标值变异完成后的列表
#         mutation_point_i = copy.deepcopy(mutation_point)
#         mutation_point_i['targ'] = v
#         mutation_point_i['is_mutate'] = True
#         mutation_points.append(mutation_point_i)
#     return mutation_points

def mutate_data(mutation_point):
    """根据变异点数据进行变异
        这里包含参数的名称、
    
    """
    
    try:
        src = mutation_point.get('src')
        src_type = str(mutation_point.get('src_type'))
        targ_type = str(mutation_point.get('targ_type'))
        
        # 如果缺少必要参数则返回空列表
        # if not all([src, src_type, targ_type]):
        #     logger.warning("Missing required mutation parameters")
        #     return []
            
        # 获取对应的变异算法；None 表示无有意义变异（NoneType/未支持
        # 类型），跳过该变异点（debug 级日志，不再作为错误刷屏）
        mutation_algorithm = get_mutation_algorithm(src_type, targ_type)
        if mutation_algorithm is None:
            logger.debug(f"跳过变异点 (src_type={src_type}, "
                         f"src={str(src)[:80]!r})")
            return []

        # 进行变异
        targs = mutation_algorithm(src, src)
        # 参数守卫：过滤必然类型不符/值域违规的取值（上游预防，无信息时放行）
        targs = param_guard.filter_targs(mutation_point, targs)
        if not targs:
            return []
        mutation_points = []
        for v in targs:# targs是目标值变异完成后的列表
            mutation_point_i = copy.deepcopy(mutation_point)
            mutation_point_i['targ'] = v
            # if "str" in src_type :
            #     mutation_point_i['targ'] = f';touch {mutation_point_i["api_name"].strip()}_Q{mutation_point_i["src"].strip()}.txt'
            mutation_point_i['is_mutate'] = True
            mutation_points.append(mutation_point_i)
            
        return mutation_points
        
    except Exception as e:
        logger.error(f"Error in mutate_data: {str(e)}")
        return []