import random

def mutate_int(src, targ):
    """变异整数类型的数据"""
    return [2**63-1, 2**31-1, 0, -36028797018963968]

def mutate_float(src, targ):
    """变异浮点类型的数据"""
    return [7.89645e+16,-1.0,-7.89645e+16]

def mutate_str(src, targ):
    """变异字符串类型的数据（原实现为返回空列表的桩函数，此处补齐：
    空串 / 超长串 / 数字串 / 负号串 / None 字面量，用于类型不匹配类负向测试）"""
    return ["", "a" * 1024, "0", "-1", "None"]

def mutate_bool(src, targ):
    """变异布尔类型的数据（取反 + 双边界，与原值去重）"""
    out = [not src, True, False]
    seen, uniq = set(), []
    for v in out:
        if v not in seen and v is not src:
            seen.add(v)
            uniq.append(v)
    return uniq

def mutate_list(src, targ):
    """变异列表类型的数据（空列表补单元素长度边界变体）"""
    if len(src) == 0:
        return [[2**63-1], [0]]
    return  [[2**63-1]*len(src),[0]*len(src)]

def mutate_dict(src, targ):
    """变异字典类型的数据（原实现返回 [targ]，与原值相同等于复制种子，
    变异无意义；改为空字典变体做缺参/空映射负向测试）"""
    return [{}]

def mutate_tuple(src, targ):
    """变异字典类型的数据"""
    # return [targ]
    if isinstance(src, tuple):
        return [tuple(targ if isinstance(x, int) else mutate_tuple(x, targ) for x in src)]
    else:
        raise ValueError("src must be a tuple")


# 可以根据需要添加更多的变异算法