import numpy as np

trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy 2.x renamed trapz -> trapezoid
