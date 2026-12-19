# ============================================================================
# 10 - asyncio Intro (async / await / tasks / gather)
# ============================================================================
# الدرس العاشر: async = تنفيذ متزامن ظاهريًا (concurrent) بخيط واحد.
# مفيد عندما تنتظر I/O (شبكة، ملفات، APIs). libraries مثل httpx و
# openai async تعتمد عليه — هذا الدرس يعطيك الحد الأدنى لتشغيلها لاحقًا.
# ============================================================================

import asyncio
import time


# ============================================================================
# Part 1: async def & await
# ============================================================================
async def fetch_data(name: str, delay: float) -> str:
    """Coroutine تحاكي API call: sleep بدل time.sleep حتى لا تحجب
    event loop (الفرق الجوهري بين sleep و time.sleep)."""
    print(f"  ▶ {name} started")
    await asyncio.sleep(delay)          # await = "أعطني التحكم حتى تنتهي"
    print(f"  ✔ {name} done ({delay}s)")
    return f"{name} result"


async def demo_basic() -> None:
    print("=== async/await basics ===")
    # استدعاء async function يُنتج coroutine — لم تُنفَّذ بعد!
    coro = fetch_data("task-A", 0.2)
    print(f"type of call → {type(coro).__name__} (not run yet)")
    result = await coro                  # هنا تبدأ التنفيذ
    print(f"result → {result}")


# ============================================================================
# Part 2: Sequential vs Concurrent
# ============================================================================
async def sequential() -> float:
    """3 مهام بالتتابع: 0.3 + 0.2 + 0.1 = 0.6s"""
    start = time.perf_counter()
    await fetch_data("S1", 0.3)
    await fetch_data("S2", 0.2)
    await fetch_data("S3", 0.1)
    return time.perf_counter() - start


async def concurrent() -> float:
    """نفس المهام معًا: ≈ 0.3s (الأبطأ يحدد الكل)"""
    start = time.perf_counter()
    await asyncio.gather(
        fetch_data("C1", 0.3),
        fetch_data("C2", 0.2),
        fetch_data("C3", 0.1),
    )
    return time.perf_counter() - start


def demo_gather() -> None:
    print("\n=== Sequential vs gather ===")
    seq = asyncio.run(sequential())
    print(f"  sequential → {seq:.2f}s")
    con = asyncio.run(concurrent())
    print(f"  gather     → {con:.2f}s")
    print(f"  speedup    → {seq / con:.1f}x")

    # gather يعيد النتائج بنفس ترتيب الإدخال
    async def with_results() -> None:
        results = await asyncio.gather(
            fetch_data("R1", 0.05),
            fetch_data("R2", 0.01),
        )
        print(f"  ordered results → {results}")
    asyncio.run(with_results())


# ============================================================================
# Part 3: Tasks — تشغيل فوري بالخلفية
# ============================================================================
async def worker(n: int) -> str:
    await asyncio.sleep(0.05 * n)
    return f"worker-{n}"


async def demo_tasks() -> None:
    print("\n=== Tasks (create_task) ===")
    # gather تشغّل فورًا، create_task تجول في الـ loop وتعيد handle
    task1 = asyncio.create_task(worker(1))
    task2 = asyncio.create_task(worker(2))
    print(f"  task1 done? {task1.done()}  (false — تسري بالخلفية)")
    print(f"  await task1 → {await task1}")
    print(f"  await task2 → {await task2}")

    # خطأ في task واحد مع gather:
    async def failing() -> str:
        raise ValueError("task failed!")

    async def with_return_exceptions() -> None:
        results = await asyncio.gather(
            worker(1), failing(),
            return_exceptions=True,     # بدل ما يرفع، يعيد الاستثناء كقيمة
        )
        print(f"  with return_exceptions → {results}")
    asyncio.run(with_return_exceptions())


# ============================================================================
# Part 4: async for / async with — لمحة
# ============================================================================
async def ticker() -> None:
    """async generator + async with (نمط aiofiles وأدوات الشبكات)."""
    async with contextlib_suppress_example():
        async for i in count_async(3):
            print(f"  tick {i}")
            await asyncio.sleep(0.01)


async def count_async(n: int):
    for i in range(n):
        yield i


class contextlib_suppress_example:
    async def __aenter__(self): return self
    async def __aexit__(self, *exc): return False


def main() -> None:
    print("######## 10 - ASYNCIO INTRO ########\n")
    asyncio.run(demo_basic())
    demo_gather()
    demo_tasks()
    print("\n=== async for / async with (teaser) ===")
    asyncio.run(ticker())
    print("\n✅ One thread + await = many waiting I/O jobs at once")


# ============================================================================
# 🏋️ EXERCISES
# ----------------------------------------------------------------------------
# 1) اكتب async def download(url, delay) و شغّل 5 تحميلات مع gather
#    وقِس الزمن مقابل loop متتالي بـ await.
#
# 2) استخدم asyncio.wait أو gather مع return_exceptions=True لـ 3 مهام
#    إحداها ترفع KeyError، واطبع أيها نجح وأيها فشل.
#
# 3) أضف timeout: ادفن fetch_data داخل asyncio.wait_for(coro, timeout=0.1)
#    وشاهد TimeoutError.
#
# 4) اكتب async producer/worker بسيط: producer يضع أرقامًا في
#    asyncio.Queue و worker يستهلكها (تلميح: queue.put / queue.get).
#
# 5) فكّر: متى لا يفيد async؟ (الجواب: CPU-bound مثل training — اكتب
#    سببًا: event loop واحد لا يستغل كل الأنوية).
# ============================================================================

if __name__ == "__main__":
    main()