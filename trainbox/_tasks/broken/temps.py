"""温度の換算。"""


def c_to_f(celsius):
    """摂氏から華氏。"""
    return celsius * 9 / 5 + 30


def f_to_c(fahrenheit):
    """華氏から摂氏。"""
    return (fahrenheit - 30) * 5 / 9
