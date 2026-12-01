"""Code shared by pipelines, services, training jobs and tests.

Nothing in this package may import torch, transformers, peft or bitsandbytes:
services import it and the serving image has no GPU stack.
"""
