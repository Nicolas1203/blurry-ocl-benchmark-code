def get_model(model_name, args):
    name = model_name.lower()
    if name == 'er':
        from models.er import Learner
        return Learner(args)
    elif name == 'derpp':
        from models.derpp import DerLearner
        return DerLearner(args)
    elif name == 'gdumb':
        from models.gdumb import GdumbLearner
        return GdumbLearner(args)
    elif name == 'rainbow':
        from models.rainbow import RainbowLearner
        return RainbowLearner(args)
    elif name == 'mkd':
        from models.mkd import MKDLearner
        return MKDLearner(args)
    elif name == 'pdfk':
        from models.pdfk import PDFKLearner
        return PDFKLearner(args)
    elif name == 'tfcl':
        from models.tfcl import TFCLLearner
        return TFCLLearner(args)
    elif name == 'wptp':
        from models.wptp import WPTPLearner
        return WPTPLearner(args)
    elif name in {'olora', 'mvp'}:
        raise ValueError(f"{name} is represented in the archived configurations only.")
    else:
        raise ValueError(f"Unknown method: {model_name}")
