"""Sesión 4: errores, estimadores residuales y adaptatividad.

Python 3 + NumPy. Reutiliza los programas de Clase_2 y Clase_3.
Ejecutar: python3 analisis_error.py --verificar
Exportar tablas: python3 analisis_error.py --csv-dir resultados
Las matrices son densas y las demostraciones usan mallas pequeñas.
"""
from pathlib import Path
import argparse
import csv
import sys
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "Clase_2"))
sys.path.insert(0, str(RAIZ / "Clase_3"))
import fem1d
import fem2d


def residual_1d(nodos, U, f):
    """Indicadores cuadrados para Poisson P1 y Dirichlet en ambos extremos.

    eta_K² = h_K² integral_K f² + 1/2 suma_j H_j J_j²,
    donde j recorre extremos interiores de K y H_j=(h_izq+h_der)/2.
    La norma nodal de un salto en 1D es su valor absoluto.
    Las integrales usan tres puntos de Gauss por intervalo.
    """
    x = np.asarray(nodos, dtype=float)
    U = np.asarray(U, dtype=float)
    if x.ndim != 1 or U.shape != x.shape or len(x) < 2:
        raise ValueError("Se necesitan nodos y valores con el mismo tamaño")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(U)):
        raise ValueError("Nodos y solución deben ser finitos")
    h = np.diff(x)
    if np.any(h <= 0):
        raise ValueError("Los nodos deben ser estrictamente crecientes")
    z, w = np.polynomial.legendre.leggauss(3)
    z, w = (z+1)/2, w/2
    eta2 = np.zeros(len(h))
    for e, he in enumerate(h):
        q = x[e] + he*z
        fq = np.broadcast_to(np.asarray(f(q), dtype=float), q.shape)
        if not np.all(np.isfinite(fq)):
            raise ValueError("La carga debe ser finita")
        eta2[e] = he**3 * np.sum(w*fq**2)
    pendientes = np.diff(U)/h
    saltos = np.diff(pendientes)
    terminos = 0.5*(h[:-1]+h[1:])*saltos**2
    eta2[:-1] += 0.5*terminos
    eta2[1:] += 0.5*terminos
    return eta2


def residual_2d(puntos, triangulos, U, f):
    """Indicadores cuadrados: hK²||f||² + mitad de saltos interiores.

    Para Poisson P1 con coeficiente uno y Dirichlet en toda la frontera.
    No incluye términos de Neumann ni coeficientes variables.
    Integra f² mediante Duffy de orden 3 (exacto para f cuadrática).
    """
    p, t = fem2d._malla(puntos, triangulos)
    U = np.asarray(U, dtype=float)
    if U.shape != (len(p),) or not np.all(np.isfinite(U)):
        raise ValueError("Se necesita un valor finito por nodo")
    lam, w = fem2d.cuadratura_triangulo(3)
    eta2 = np.zeros(len(t))
    grad = np.zeros((len(t), 2))
    aristas = {}
    for k, ids in enumerate(t):
        v = p[ids]
        area, G = fem2d.geometria(v)
        grad[k] = U[ids] @ G
        hK = max(np.linalg.norm(v[i]-v[j]) for i, j in ((0, 1), (1, 2), (2, 0)))
        fq = fem2d._datos(f, lam @ v)
        eta2[k] = hK**2 * 2*area * np.sum(w*fq**2)
        for i, j in ((ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])):
            aristas.setdefault(tuple(sorted((int(i), int(j)))), []).append(k)
    for (i, j), vecinos in aristas.items():
        if len(vecinos) > 2:
            raise ValueError("Malla no conforme: incidencia de arista inválida")
        if len(vecinos) == 2:
            lado = p[j]-p[i]
            longitud = np.linalg.norm(lado)
            normal = np.array([lado[1], -lado[0]])/longitud
            a, b = vecinos
            salto = (grad[a]-grad[b]) @ normal
            # h_e ||J_e||_L2(e)^2 = longitud² * salto².
            contrib = 0.5*longitud**2*salto**2
            eta2[a] += contrib
            eta2[b] += contrib
    return eta2


def marcar(eta2, theta=0.5):
    """Marcado de Dörfler: mínimo prefijo ordenado con theta de la suma."""
    v = np.asarray(eta2, dtype=float)
    if v.ndim != 1 or not np.all(np.isfinite(v)) or np.any(v < 0):
        raise ValueError("Los indicadores cuadrados deben ser finitos y no negativos")
    if not 0 < theta <= 1:
        raise ValueError("theta debe pertenecer a (0,1]")
    if not len(v) or np.sum(v) == 0:
        return np.array([], dtype=int)
    orden = np.argsort(-v, kind="stable")
    acumulada = np.cumsum(v[orden])
    n = min(len(v), int(np.searchsorted(acumulada, theta*acumulada[-1]))+1)
    return orden[:n]


def refinar_1d(nodos, marcados):
    """Bisección y cierre para mantener cociente de longitudes vecinas <=2."""
    x = np.asarray(nodos, dtype=float)
    ids = np.asarray(marcados, dtype=int)
    if x.ndim != 1 or len(x) < 2 or not np.all(np.isfinite(x)) or np.any(np.diff(x) <= 0):
        raise ValueError("Malla 1D inválida")
    if ids.ndim != 1 or np.any(ids < 0) or np.any(ids >= len(x)-1):
        raise ValueError("Índices de elementos fuera de rango")
    x = np.sort(np.r_[x, (x[ids]+x[ids+1])/2])
    x = np.unique(x)
    while True:
        h = np.diff(x)
        grandes_izq = np.flatnonzero(h[:-1] > 2*h[1:]*(1+1e-12))
        grandes_der = np.flatnonzero(h[1:] > 2*h[:-1]*(1+1e-12))+1
        ids = np.unique(np.r_[grandes_izq, grandes_der])
        if not len(ids):
            return x
        x = np.sort(np.r_[x, (x[ids]+x[ids+1])/2])


A_PULSO, B_PULSO, AMPLITUD = 7/16, 9/16, 100.0
C_PULSO = AMPLITUD/2*((1-A_PULSO)**2-(1-B_PULSO)**2)


def carga_local(x):
    return AMPLITUD*((x > A_PULSO) & (x < B_PULSO))


def exacta_local(x):
    return C_PULSO*x-AMPLITUD/2*(np.maximum(x-A_PULSO, 0)**2
                                - np.maximum(x-B_PULSO, 0)**2)


def derivada_local(x):
    return C_PULSO-AMPLITUD*(np.maximum(x-A_PULSO, 0)-np.maximum(x-B_PULSO, 0))


def experimento_adaptativo(pasos=7, theta=0.5):
    """Compara con una malla uniforme que tiene al menos tantos elementos.

    N_uniforme es el múltiplo de 16 inmediatamente superior o igual a N_adap.
    Ambas familias alinean los saltos de f con nodos; así no hay error de
    cuadratura en las cargas ni en los errores del ejemplo localizado.
    """
    x = np.linspace(0, 1, 17)
    filas = []
    for paso in range(pasos):
        x, U = fem1d.resolver(x, carga_local)
        e0, e1, _ = fem1d.errores(x, U, exacta_local, derivada_local)
        eta2 = residual_1d(x, U, carga_local)
        N = len(x)-1
        Nu = 16*((N+15)//16)
        xu, Uu = fem1d.resolver(np.linspace(0, 1, Nu+1), carga_local)
        _, eu, _ = fem1d.errores(xu, Uu, exacta_local, derivada_local)
        filas.append((paso, N, Nu, e0, e1, np.sqrt(np.sum(eta2)), eu))
        if paso < pasos-1:
            x = refinar_1d(x, marcar(eta2, theta))
    return filas, x, U


def verificar():
    # Identidad independiente para f=1 y mallas uniformes.
    for N in (2, 4, 8, 16):
        x, U = fem1d.resolver(np.linspace(0, 1, N+1), lambda x: 1.0)
        eta2 = residual_1d(x, U, lambda x: 1.0)
        h = 1/N
        np.testing.assert_allclose(np.sum(eta2), 2*h**2-h**3, rtol=1e-11)
        e0, e1, _ = fem1d.errores(x, U, lambda x: x*(1-x)/2, lambda x: .5-x)
        np.testing.assert_allclose(e1**2, h**2/12, rtol=1e-11)
        # El residual nodal antiguo puede ser cero sin que el error lo sea.
        nodal = 1+(U[:-2]-2*U[1:-1]+U[2:])/h**2
        np.testing.assert_allclose(nodal, 0, atol=1e-11)
        assert e1 > 0
    np.testing.assert_array_equal(marcar([4., 3., 2., 1.], .5), [0, 1])
    assert len(marcar([0., 0.])) == 0
    x = refinar_1d(np.linspace(0, 1, 5), [1])
    np.testing.assert_allclose(x, [0, .25, .375, .5, .75, 1])
    # Estimador 2D nulo para una función afín armónica.
    p, t = fem2d.malla_cuadrado(4)
    U = 1+2*p[:, 0]-3*p[:, 1]
    assert np.sum(residual_2d(p, t, U, lambda x, y: 0)) < 1e-24
    # Para u_h=0 y f=1 en los cuatro triángulos: suma hK²*área=1.
    p, t = fem2d.malla_centro()
    np.testing.assert_allclose(np.sum(residual_2d(p, t, np.zeros(5), lambda x, y: 1)), 1)
    U = fem2d.resolver(p, t, lambda x, y: 1)
    eta = residual_2d(p, t, U, lambda x, y: 1)
    eta_r = residual_2d(p, t[:, [0, 2, 1]], U, lambda x, y: 1)
    np.testing.assert_allclose(eta, eta_r, atol=1e-13)
    filas, x, U = experimento_adaptativo()
    assert filas[-1][4] < filas[0][4]/5
    assert filas[-1][4] < filas[-1][6]
    h = np.diff(x)
    assert np.max(np.maximum(h[:-1]/h[1:], h[1:]/h[:-1])) <= 2+1e-10
    # Fórmula exacta de error por elemento para la carga constante a trozos.
    medias = (x[:-1]+x[1:])/2
    exacto2 = np.sum(carga_local(medias)**2*h**3/12)
    np.testing.assert_allclose(filas[-1][4]**2, exacto2, rtol=1e-10)
    print("Verificación correcta: residuales, saltos, marcado, orientación y adaptatividad.")


def guardar(ruta, encabezado, filas):
    with ruta.open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(encabezado)
        escritor.writerows(filas)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verificar", action="store_true")
    parser.add_argument("--csv-dir", type=Path)
    args = parser.parse_args()
    if args.verificar:
        verificar()
    filas1 = []
    print("\nf=1 en 1D: N, error energía, estimador, efectividad")
    for N in (4, 8, 16, 32, 64):
        x, U = fem1d.resolver(np.linspace(0, 1, N+1), lambda x: 1.0)
        e0, e1, _ = fem1d.errores(x, U, lambda x: x*(1-x)/2, lambda x: .5-x)
        eta = np.sqrt(np.sum(residual_1d(x, U, lambda x: 1)))
        filas1.append((N, 1/N, e0, e1, eta, eta/e1))
        print(f"{N:3d} {e1:.6e} {eta:.6e} {eta/e1:.4f}")
    filas2 = []
    print("\nSolución fabricada 2D: n, error energía, estimador, efectividad")
    for n in (4, 8, 16):
        p, t = fem2d.malla_cuadrado(n)
        U = fem2d.resolver(p, t, fem2d.carga)
        e0, e1, _ = fem2d.errores(p, t, U, fem2d.exacta, fem2d.gradiente)
        eta = np.sqrt(np.sum(residual_2d(p, t, U, fem2d.carga)))
        filas2.append((n, len(t), e0, e1, eta, eta/e1))
        print(f"{n:3d} {e1:.6e} {eta:.6e} {eta/e1:.4f}")
    filasA, x, U = experimento_adaptativo()
    print("\nCarga localizada: paso, N adaptativo, N uniforme, error adaptativo, error uniforme")
    for paso, N, Nu, e0, e1, eta, eu in filasA:
        print(f"{paso:2d} {N:4d} {Nu:4d} {e1:.6e} {eu:.6e}")
    if args.csv_dir:
        args.csv_dir.mkdir(parents=True, exist_ok=True)
        guardar(args.csv_dir/"estimador_1d.csv",
                ["N", "h", "error_L2", "error_energia", "eta", "efectividad"], filas1)
        guardar(args.csv_dir/"estimador_2d.csv",
                ["n", "triangulos", "error_L2", "error_energia", "eta", "efectividad"], filas2)
        guardar(args.csv_dir/"adaptatividad_1d.csv",
                ["paso", "N_adap", "N_uniforme", "error_L2_adap", "error_energia_adap", "eta", "error_energia_uniforme"], filasA)
        guardar(args.csv_dir/"malla_adaptativa_final.csv", ["x", "U"], zip(x, U))
        print(f"\nTablas guardadas en {args.csv_dir}")


if __name__ == "__main__":
    main()
