"""What the customer claims in each golden refund case (None = the whole order)."""

from services.policy import Claim

CLAIMS = {
    "G01": [Claim("PANEER-200", 1)],
    "G02": [Claim("TOMATO-1KG", 2)],
    "G03": [Claim("CURD-400", 1)],
    "G04": [Claim("ATTA-5KG", 1)],
    "G05": [Claim("SHAMPOO-340", 1)],
    "G06": None,
    "G07": [Claim("OIL-1L", 1), Claim("SPINACH-BN", 2)],
    "G08": [Claim("CHICKEN-500", 1)],
    "G09": [Claim("LAUNDRY-2L", 1)],
    "G10": None,
    "G11": [Claim("HAMPER-SAFFRON", 1)],
    "G12": [Claim("MUSHROOM-200", 1)],
    "G13": [Claim("POMEGRN-1KG", 1)],
}
