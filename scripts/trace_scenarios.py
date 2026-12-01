"""Deterministic eager forward examples; operations inside lambdas are captured."""
from trace_scenarios_extended import extra_scenarios
from trace_scenarios_more import more_scenarios
from trace_variants import VARIANTS, scenario as variant_scenario, input_metadata

CASE_NAMES = [
    'reshape-contiguous', 'reshape-transposed', 'repeat', 'stack', 'add', 'sin', 'linear',
    'flatten', 'flatten-transposed', 'transpose', 'permute', 'squeeze-unsqueeze',
    'expand', 'clone', 'contiguous-transposed', 'slice', 'select', 'split', 'cat',
    'add-scalar', 'add-broadcast', 'mul', 'div', 'exp', 'pow', 'sum', 'mean', 'amax',
    'softmax', 'log-softmax', 'relu', 'gelu', 'layer-norm', 'linear-bias',
    'matmul-vector', 'matmul-matrix', 'matmul-batched', 'view-add-reshape', 'linear-relu',
]
CASE_NAMES += list(extra_scenarios(None))
CASE_NAMES += list(more_scenarios(None))
CASE_NAMES += list(VARIANTS)

def scenario(torch, name, device):
    if name in VARIANTS: return variant_scenario(torch,name,device)
    f = torch.nn.functional
    calls = {
        'reshape-contiguous': ('形状与视图', '连续输入 reshape', 'x.reshape(2, 6)', lambda x,y: x.reshape(2,6)),
        'reshape-transposed': ('形状与视图', '非连续输入 reshape', 'x.reshape(2, 6) # x 已转置', lambda x,y: x.reshape(2,6)),
        'repeat': ('形状与视图', '重复张量', 'x.repeat(2, 1)', lambda x,y: x.repeat(2,1)),
        'stack': ('拼接与索引', '新增维度堆叠', 'torch.stack([x, y])', lambda x,y: torch.stack([x,y])),
        'add': ('逐元素计算', '同形状张量相加', 'torch.add(x, y)', lambda x,y: torch.add(x,y)),
        'sin': ('逐元素计算', '正弦', 'x.sin()', lambda x,y: x.sin()),
        'linear': ('矩阵与网络', '无偏置线性层', 'F.linear(x, y)', lambda x,y: f.linear(x,y)),
        'flatten': ('形状与视图', '连续输入展平', 'x.flatten()', lambda x,y: x.flatten()),
        'flatten-transposed': ('形状与视图', '转置后展平', 'x.t().flatten()', lambda x,y: x.t().flatten()),
        'transpose': ('形状与视图', '交换维度', 'x.transpose(0, 1)', lambda x,y: x.transpose(0,1)),
        'permute': ('形状与视图', '重排维度', 'x.permute(1, 0)', lambda x,y: x.permute(1,0)),
        'squeeze-unsqueeze': ('形状与视图', '插入再移除维度', 'x.unsqueeze(0).squeeze(0)', lambda x,y: x.unsqueeze(0).squeeze(0)),
        'expand': ('形状与视图', '广播视图', 'x[:1].expand(3, 4)', lambda x,y: x[:1].expand(3,4)),
        'clone': ('形状与视图', '复制张量', 'x.clone()', lambda x,y: x.clone()),
        'contiguous-transposed': ('形状与视图', '转置后连续化', 'x.t().contiguous()', lambda x,y: x.t().contiguous()),
        'slice': ('拼接与索引', '步长切片', 'x[:, ::2]', lambda x,y: x[:,::2]),
        'select': ('拼接与索引', '选取一行', 'x.select(0, 1)', lambda x,y: x.select(0,1)),
        'split': ('拼接与索引', '沿维度分块', 'x.split(2, dim=1)', lambda x,y: x.split(2,dim=1)),
        'cat': ('拼接与索引', '沿原维度拼接', 'torch.cat([x, y], dim=0)', lambda x,y: torch.cat([x,y],dim=0)),
        'add-scalar': ('逐元素计算', '张量加标量', 'x + 2', lambda x,y: x+2),
        'add-broadcast': ('逐元素计算', '广播相加', 'x + y[0]', lambda x,y: x+y[0]),
        'mul': ('逐元素计算', '张量相乘', 'x * y', lambda x,y: x*y),
        'div': ('逐元素计算', '张量相除', 'x / y', lambda x,y: x/y),
        'exp': ('逐元素计算', '指数', 'x.exp()', lambda x,y: x.exp()),
        'pow': ('逐元素计算', '标量指数幂', 'x.pow(2)', lambda x,y: x.pow(2)),
        'sum': ('归约与归一化', '按行求和', 'x.sum(dim=1)', lambda x,y: x.sum(dim=1)),
        'mean': ('归约与归一化', '按行求均值', 'x.mean(dim=1)', lambda x,y: x.mean(dim=1)),
        'amax': ('归约与归一化', '按行求最大值', 'x.amax(dim=1)', lambda x,y: x.amax(dim=1)),
        'softmax': ('归约与归一化', 'Softmax', 'F.softmax(x, dim=-1)', lambda x,y: f.softmax(x,dim=-1)),
        'log-softmax': ('归约与归一化', 'LogSoftmax', 'F.log_softmax(x, dim=-1)', lambda x,y: f.log_softmax(x,dim=-1)),
        'relu': ('矩阵与网络', 'ReLU 激活', 'F.relu(x)', lambda x,y: f.relu(x)),
        'gelu': ('矩阵与网络', 'GELU 激活', 'F.gelu(x)', lambda x,y: f.gelu(x)),
        'layer-norm': ('归约与归一化', 'LayerNorm', 'F.layer_norm(x, (4,))', lambda x,y: f.layer_norm(x,(4,))),
        'linear-bias': ('矩阵与网络', '带偏置线性层', 'F.linear(x, y, y[:, 0])', lambda x,y: f.linear(x,y,y[:,0])),
        'matmul-vector': ('矩阵与网络', '向量内积', 'x[0] @ y[0]', lambda x,y: x[0] @ y[0]),
        'matmul-matrix': ('矩阵与网络', '矩阵乘法', 'x @ y.t()', lambda x,y: x @ y.t()),
        'matmul-batched': ('矩阵与网络', '批量矩阵乘法', 'x.unsqueeze(0) @ y.t().unsqueeze(0)', lambda x,y: x.unsqueeze(0) @ y.t().unsqueeze(0)),
        'view-add-reshape': ('组合脚本', '视图、加法再 reshape', '(x.t() + y.t()).reshape(2, 6)', lambda x,y: (x.t()+y.t()).reshape(2,6)),
        'linear-relu': ('组合脚本', '线性层接 ReLU', 'F.relu(F.linear(x, y))', lambda x,y: f.relu(f.linear(x,y))),
    }
    calls.update(extra_scenarios(torch))
    calls.update(more_scenarios(torch))
    host = torch.arange(12,dtype=torch.float32).reshape(3,4)
    host_y = torch.ones_like(host)
    x,y = host.to(device),host_y.to(device)
    if name == 'reshape-transposed': x,host = x.t(),host.t()
    expected_host,expected_y = host.clone(),host_y.clone()
    group,title,expression,fn = calls[name]
    context = {'expression':expression,'group':group,'title':title,
        'inputs':[input_metadata(n,t) for n,t in [('x',x),('y',y)]],
        'setup':'x=arange(12,float32).reshape(3,4); y=ones(3,4); transfers before capture; only reshape-transposed pre-transposes x'}
    return lambda:fn(x,y),lambda:fn(expected_host,expected_y),context
