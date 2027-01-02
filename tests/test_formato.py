from app.formato import formato_whatsapp


def test_negrita_markdown_pasa_a_whatsapp():
    assert formato_whatsapp("La limpieza cuesta **Bs 180**.") == "La limpieza cuesta *Bs 180*."


def test_varias_negritas_y_guiones():
    assert formato_whatsapp("**Láser** y __masaje__") == "*Láser* y *masaje*"


def test_titulos_y_sueltos():
    assert formato_whatsapp("### Precios\nmasaje ** Bs 150") == "Precios\nmasaje  Bs 150"


def test_texto_normal_no_cambia():
    t = "Hola, ¿te va el *jueves* a las 15:00? 2*3"
    assert formato_whatsapp(t) == t
