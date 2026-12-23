
def create_engine(engine_name, **kwargs):
    benchmark = kwargs.get('benchmark')
    if benchmark.startswith('libero'):
        from .LiberoEngine import build_libero_engine
        ENGINE_REPO = {'build_libero_engine': build_libero_engine}
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")

    return ENGINE_REPO[engine_name](**kwargs)