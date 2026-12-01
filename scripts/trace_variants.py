"""Input factories run outside capture; every condition has a CPU counterpart."""
VARIANTS = {
    **{f'add-{dtype}': ('add', f'add 输入 {dtype}', 'dtype', dtype)
       for dtype in ('float64','float16','bfloat16','int32','int64')},
    'add-zero-dim': ('add','add 零维张量','shape','scalar'),
    'add-empty': ('add','add 空张量','shape','empty'),
    'add-row-broadcast': ('add','add 行广播输入','shape','broadcast'),
    'add-transposed-input': ('add','add 非连续输入','layout','transpose'),
    'add-strided-input': ('add','add 步长切片输入','layout','slice'),
    'add-expanded-input': ('add','add 零步长广播输入','layout','expand'),
    'matmul-float64': ('matmul-matrix','matmul 输入 float64','dtype','float64'),
    'matmul-transposed-input': ('matmul-matrix','matmul 非连续输入','layout','transpose'),
    'matmul-empty-input': ('matmul-matrix','matmul 空输出','shape','empty'),
    'sum-int64-input': ('sum','sum 输入 int64','dtype','int64'),
    'sum-float64-input': ('sum','sum 输入 float64','dtype','float64'),
    'sum-empty-input': ('sum','sum 空维度输入','shape','empty'),
    'sum-transposed-input': ('sum','sum 非连续输入','layout','transpose'),
    'sum-dim0': ('sum','sum 沿第零维','parameter','dim0'),
    'sum-all-dims': ('sum','sum 全维度归约','parameter','all'),
    'reshape-empty-input': ('reshape-contiguous','reshape 空张量','shape','empty'),
    'reshape-sliced-input': ('reshape-contiguous','reshape 步长切片输入','layout','slice'),
}

def input_metadata(name, tensor):
    return dict(name=name, shape=list(tensor.shape), stride=list(tensor.stride()),
                dtype=str(tensor.dtype), device=str(tensor.device), requires_grad=tensor.requires_grad,
                layout=str(tensor.layout), storage_offset=tensor.storage_offset(),
                contiguous=tensor.is_contiguous())

def scenario(torch, name, device):
    family,title,axis,value=VARIANTS[name]
    dtype=getattr(torch,value) if axis=='dtype' else torch.float32
    # Separate allocations for actual and reference inputs, preserving each layout.
    def inputs(target):
        shape=(3,4)
        if value=='scalar': shape=()
        if value=='empty': shape=(3,0) if family=='sum' else (0,4)
        count=1
        for dim in shape: count*=dim
        x=torch.arange(count,dtype=dtype).reshape(shape).to(target)
        y=torch.ones(shape,dtype=dtype).to(target)
        if value=='transpose': x,y=x.t(),y.t()
        elif value=='slice': x,y=x[:,::2],y[:,::2]
        elif value=='expand': x,y=x[:1].expand(3,4),y[:1].expand(3,4)
        elif value=='broadcast': y=y[:1]
        return x,y
    x,y=inputs(device)
    hx,hy=inputs('cpu')
    params={}
    if family=='add':
        expression='torch.add(x, y)'; fn=lambda a,b:torch.add(a,b)
    elif family=='matmul-matrix':
        expression='x @ y.t()'; fn=lambda a,b:a @ b.t()
    elif family=='sum':
        dim=0 if value=='dim0' else None if value=='all' else 1
        params={'dim':dim};expression=f'x.sum(dim={dim})';fn=lambda a,b:a.sum(dim=dim)
    else:
        shape=(2,0) if value=='empty' else (2,3)
        params={'shape':list(shape)};expression=f'x.reshape{shape}';fn=lambda a,b:a.reshape(shape)
    context=dict(title=title,group='输入条件变体',expression=expression,variant_of=family,
        variant_axis=axis,variant_value=value,parameters=params,
        inputs=[input_metadata('x',x),input_metadata('y',y)],
        setup=f'Independent arange/ones inputs; {axis}={value}; device transfer and layout preparation before capture')
    return lambda:fn(x,y),lambda:fn(hx,hy),context
