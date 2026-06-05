import inspect

try:
    from funasr import AutoModel
    print('AutoModel imported')
    print('generate signature:', inspect.signature(AutoModel.generate))
    doc = AutoModel.generate.__doc__
    print('generate doc:', doc[:1000] if doc else 'None')
except Exception as e:
    print('ERROR', type(e).__name__, e)
