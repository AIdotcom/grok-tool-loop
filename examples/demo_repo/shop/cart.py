from .pricing import apply_discount


class Cart:
    """A shopping cart that keeps items as (sku, unit_price, qty)."""

    def __init__(self):
        self.items = []

    def add(self, sku, unit_price, qty=1):
        # TODO: merge lines with the same sku
        self.items.append((sku, unit_price, qty))

    def subtotal(self):
        return sum(price * qty for _, price, qty in self.items)

    def total(self, code=None):
        return apply_discount(self.subtotal(), code)


def empty_cart():
    return Cart()
