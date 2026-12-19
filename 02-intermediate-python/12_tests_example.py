# ============================================================================
# 12 - Tests Example: pytest suite for a ShoppingCart class
# ============================================================================
# التطبيق العملي للدرس 11: كلاس ShoppingCart + مجموعة اختبارات pytest
# حقيقية تمشي بالأمر:  pytest 12_tests_example.py -v
# كل اختبار يغطي سلوكًا واحدًا (unit test) — هذا هو النمط المهني.
# ============================================================================

import pytest

from dataclasses import dataclass


# ============================================================================
# The class under test
# ============================================================================
class ShoppingCart:
    """A tiny shop cart — our test subject (الموضوع المُختبَر)."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[float, int]] = {}   # name → (price, qty)

    def add(self, name: str, price: float, qty: int = 1) -> None:
        if price < 0:
            raise ValueError("price must be >= 0")
        if qty < 1:
            raise ValueError("qty must be >= 1")
        old_price, old_qty = self._items.get(name, (price, 0))
        self._items[name] = (price, old_qty + qty)

    def remove(self, name: str) -> None:
        if name not in self._items:
            raise KeyError(f"Item not in cart: {name!r}")
        del self._items[name]

    def total(self) -> float:
        return round(sum(p * q for p, q in self._items.values()), 2)

    @property
    def count(self) -> int:
        return sum(q for _, q in self._items.values())

    def apply_discount(self, percent: float) -> None:
        if not 0 <= percent <= 100:
            raise ValueError("percent must be 0..100")
        self._items = {
            n: (round(p * (1 - percent / 100), 2), q)
            for n, (p, q) in self._items.items()
        }


# ============================================================================
# Fixtures — بيانات جاهزة تُحقن بالاسم
# ============================================================================
@pytest.fixture
def empty_cart() -> ShoppingCart:
    """كائن جديد لكل اختبار (fixture يُستدعى قبل كل test)."""
    return ShoppingCart()


@pytest.fixture
def filled_cart() -> ShoppingCart:
    """Cart جاهز: 2 pens @5 + 1 bag @40 = 50 total."""
    cart = ShoppingCart()
    cart.add("pen", 5.0, qty=2)
    cart.add("bag", 40.0)
    return cart


# ============================================================================
# Tests — happy paths
# ============================================================================
def test_add_single_item(empty_cart: ShoppingCart) -> None:
    empty_cart.add("pen", 5.0)
    assert empty_cart.total() == 5.0


def test_add_same_item_twice_increases_qty(empty_cart: ShoppingCart) -> None:
    empty_cart.add("pen", 5.0)
    empty_cart.add("pen", 5.0)          # نفس الصنف → qty=2
    assert empty_cart.count == 2
    assert empty_cart.total() == 10.0


def test_total_of_filled_cart(filled_cart: ShoppingCart) -> None:
    assert filled_cart.total() == 50.0


def test_remove_item(filled_cart: ShoppingCart) -> None:
    filled_cart.remove("bag")
    assert filled_cart.total() == 10.0
    assert "bag" not in filled_cart._items


# ============================================================================
# Tests — edge cases & errors
# ============================================================================
def test_empty_cart_total_is_zero(empty_cart: ShoppingCart) -> None:
    assert empty_cart.total() == 0
    assert empty_cart.count == 0


def test_add_negative_price_raises(empty_cart: ShoppingCart) -> None:
    with pytest.raises(ValueError, match="price"):
        empty_cart.add("pen", -1.0)


def test_remove_missing_item_raises(filled_cart: ShoppingCart) -> None:
    with pytest.raises(KeyError):
        filled_cart.remove("laptop")


# ============================================================================
# Tests — parametrize (نفس الاختبار × بيانات متعددة)
# ============================================================================
@pytest.mark.parametrize("prices,qtys,expected", [
    ([5.0], [2], 10.0),
    ([1.5, 2.5], [2, 2], 8.0),
    ([100.0, 0.5], [1, 3], 101.5),
])
def test_totals_parametrized(prices: list, qtys: list, expected: float) -> None:
    cart = ShoppingCart()
    for price, qty in zip(prices, qtys):
        cart.add(f"item-{price}", price, qty)
    assert cart.total() == expected


def test_discount(filled_cart: ShoppingCart) -> None:
    filled_cart.apply_discount(10)      # 50 → 45
    assert filled_cart.total() == 45.0


def test_discount_invalid_raises(empty_cart: ShoppingCart) -> None:
    with pytest.raises(ValueError, match="percent"):
        empty_cart.apply_discount(150)