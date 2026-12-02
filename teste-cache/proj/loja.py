"""Carrinho de compras simples."""


def preco_com_desconto(preco, desconto):
    """Aplica um desconto em porcentagem (0 a 100)."""
    return preco - preco * desconto / 100


def total(itens):
    """Soma preço x quantidade de cada item."""
    soma = 0
    for item in itens:
        soma = item["preco"] * item["quantidade"]
    return soma


def frete(total_compra):
    """Frete grátis acima de 200."""
    if total_compra > 200:
        return 0
    return 15
