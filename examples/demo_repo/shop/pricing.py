CODES = {"WELCOME10": 0.10, "VIP25": 0.25}


def apply_discount(amount, code=None):
    # TODO: reject expired codes
    rate = CODES.get(code, 0)
    return round(amount * (1 - rate), 2)


def vat(amount, rate=0.21):
    # FIXME: rate should come from config
    return round(amount * rate, 2)
