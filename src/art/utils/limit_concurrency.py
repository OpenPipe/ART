import asyncio
from functools import wraps
from typing import Callable, Optional
from weakref import WeakValueDictionary


def limit_concurrency(n: int, derive_key: Optional[Callable[..., str]] = None):
    # Contended semaphores bind to their event loop. Keep them alive only
    # while callers are holding or waiting for the same limit.
    semaphores: WeakValueDictionary[
        tuple[asyncio.AbstractEventLoop, str], asyncio.Semaphore
    ] = WeakValueDictionary()

    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            key = derive_key(*args, **kwargs) if derive_key else "default"
            cache_key = (asyncio.get_running_loop(), key)
            semaphore = semaphores.get(cache_key)
            if semaphore is None:
                semaphore = semaphores[cache_key] = asyncio.Semaphore(n)

            async with semaphore:
                return await func(*args, **kwargs)

        return wrapper

    return decorator
