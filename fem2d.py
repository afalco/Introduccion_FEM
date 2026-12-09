"""MEF triangular P1 para -Delta u=f en dominios poligonales.

Python 3 + NumPy. Ejecución: python3 fem2d.py --verificar
Exportación: python3 fem2d.py --csv resultados_sesion3.csv
Matrices densas para docencia; se supone una triangulación conforme válida.
Admite Dirichlet no homogéneo y Neumann g=grad(u).n sobre aristas indicadas.
"""
from collections import Counter
from pathlib import Path
import argparse
import csv
import numpy as np


def cuadratura_triangulo(orden=3):
    """Duffy: xi=r, eta=(1-r)*s; pesos sobre referencia de área 1/2.

    Regla producto de Gauss con pesos positivos. Orden m: exactitud para
    polinomios de grado total <= 2*m-2. Devuelve coordenadas baricéntricas.
    """
    z, w = np.polynomial.legendre.leggauss(orden)
    z, w = (z + 1) / 2, w / 2
    r, s = np.meshgrid(z, z, indexing="ij")
    wr, ws = np.meshgrid(w, w, indexing="ij")
    r, s = r.ravel(), s.ravel()
    lam = np.column_stack(((1-r)*(1-s), r, (1-r)*s))
    return lam, (wr * ws).ravel() * (1-r)


def geometria(vertices):
    """Devuelve área y matriz G de gradientes físicos almacenados por filas."""
    v = np.asarray(vertices, dtype=float)
    if v.shape != (3, 2) or not np.all(np.isfinite(v)):
        raise ValueError("Se necesitan tres vértices finitos en R2")
    B = np.column_stack((v[1]-v[0], v[2]-v[0]))
    det = np.linalg.det(B)
    if abs(det) <= 1e-14 * np.sum(B**2):
        raise ValueError("Triángulo degenerado o casi degenerado")
    Gref = np.array([[-1., -1.], [1., 0.], [0., 1.]])
    G = np.linalg.solve(B.T, Gref.T).T
    return abs(det)/2, G


def _datos(funcion, puntos):
    valores = np.asarray(funcion(puntos[:, 0], puntos[:, 1]), dtype=float)
    valores = np.broadcast_to(valores, (len(puntos),))
    if not np.all(np.isfinite(valores)):
        raise ValueError("La función debe devolver valores finitos")
    return valores


def _malla(puntos, triangulos):
    p = np.asarray(puntos, dtype=float)
    t0 = np.asarray(triangulos)
    if p.ndim != 2 or p.shape[1] != 2 or not np.all(np.isfinite(p)):
        raise ValueError("Los puntos deben ser una matriz finita (n,2)")
    if t0.ndim != 2 or t0.shape[1] != 3 or not len(t0):
        raise ValueError("La conectividad debe tener forma (m,3)")
    if not np.issubdtype(t0.dtype, np.integer):
        raise ValueError("Los índices de conectividad deben ser enteros")
    t = t0.astype(int)
    if np.any(t < 0) or np.any(t >= len(p)):
        raise ValueError("Índice de nodo fuera de rango")
    if len(np.unique(t)) != len(p):
        raise ValueError("Hay puntos sin ningún elemento asociado")
    if len(np.unique(np.sort(t, axis=1), axis=0)) != len(t):
        raise ValueError("Hay triángulos duplicados")
    return p, t


def aristas_frontera(triangulos):
    """Aristas que pertenecen a un solo triángulo; presupone malla conforme."""
    cuentas = Counter(tuple(sorted((int(i), int(j))))
                      for a, b, c in triangulos
                      for i, j in ((a, b), (b, c), (c, a)))
    if any(n > 2 for n in cuentas.values()):
        raise ValueError("Una arista pertenece a más de dos triángulos")
    return np.array([e for e, n in cuentas.items() if n == 1], dtype=int)


def ensamblar(puntos, triangulos, f):
    """Rigidez exacta para coeficiente uno; cargas con Duffy de orden 3."""
    p, t = _malla(puntos, triangulos)
    A = np.zeros((len(p), len(p)))
    F = np.zeros(len(p))
    lam, wref = cuadratura_triangulo(3)
    for ids in t:
        vertices = p[ids]
        area, G = geometria(vertices)
        AK = area * (G @ G.T)
        xq = lam @ vertices
        FK = 2 * area * (lam.T @ (wref * _datos(f, xq)))
        A[np.ix_(ids, ids)] += AK
        F[ids] += FK
    return A, F


def resolver(puntos, triangulos, f, dirichlet=None,
             valor=lambda x, y: 0.0, neumann=None, g=None):
    """Devuelve valores nodales con eliminación simétrica de Dirichlet.

    Por defecto, Dirichlet en toda la frontera. Para contorno mixto, pasar
    explícitamente los índices Dirichlet y las aristas Neumann (pares).
    Las demás aristas quedan con Neumann homogéneo. No admite Neumann puro.
    g(x,y) representa la derivada normal exterior, no el flujo -grad(u).n.
    """
    p, t = _malla(puntos, triangulos)
    A, F = ensamblar(p, t, f)
    bordes = aristas_frontera(t)
    if len(bordes) == 0:
        raise ValueError("La malla debe tener frontera")
    frontera = np.unique(bordes)
    if dirichlet is None:
        if neumann is not None:
            raise ValueError("Indicar los nodos Dirichlet para contorno mixto")
        D = frontera
    else:
        d0 = np.asarray(dirichlet)
        if d0.ndim != 1 or not np.issubdtype(d0.dtype, np.integer):
            raise ValueError("Dirichlet debe ser un vector de índices enteros")
        D = np.unique(d0.astype(int))
    if not len(D) or not np.all(np.isin(D, frontera)):
        raise ValueError("Se necesita Dirichlet sobre nodos de la frontera")
    if neumann is not None:
        n0 = np.asarray(neumann)
        if n0.ndim != 2 or n0.shape[1] != 2 or not np.issubdtype(n0.dtype, np.integer):
            raise ValueError("Neumann debe contener pares de índices enteros")
        claves = {tuple(e) for e in bordes}
        usados = set()
        s = np.array([(1-1/np.sqrt(3))/2, (1+1/np.sqrt(3))/2])
        formas = np.column_stack((1-s, s))
        for ids in n0:
            clave = tuple(sorted(map(int, ids)))
            if clave not in claves or clave in usados:
                raise ValueError("Arista Neumann no exterior o repetida")
            usados.add(clave)
            if g is None:
                raise ValueError("Se necesita la función de Neumann g")
            xq = formas @ p[ids]
            longitud = np.linalg.norm(p[ids[1]]-p[ids[0]])
            F[ids] += longitud * (formas.T @ (0.5 * _datos(g, xq)))
    U = np.zeros(len(p))
    U[D] = _datos(valor, p[D])
    I = np.setdiff1d(np.arange(len(p)), D)
    b = F[I] - A[np.ix_(I, D)] @ U[D]
    if len(I):
        U[I] = np.linalg.solve(A[np.ix_(I, I)], b)
    return U


def errores(puntos, triangulos, U, exacta, gradiente):
    """Errores L2, seminorma H1 y norma H1 con Duffy de orden 5.

    Integración exacta del error cuadrado para la solución polinómica de
    demostración (grado cuatro); aproximada para datos generales.
    gradiente(x,y) debe devolver una matriz con forma (n_puntos,2).
    """
    p, t = _malla(puntos, triangulos)
    U = np.asarray(U, dtype=float)
    if U.shape != (len(p),) or not np.all(np.isfinite(U)):
        raise ValueError("U debe contener un valor finito por nodo")
    lam, wref = cuadratura_triangulo(5)
    e0 = e1 = 0.0
    for ids in t:
        v = p[ids]
        area, G = geometria(v)
        xq = lam @ v
        uh = lam @ U[ids]
        duh = U[ids] @ G
        grad = np.asarray(gradiente(xq[:, 0], xq[:, 1]), dtype=float)
        if grad.shape != xq.shape or not np.all(np.isfinite(grad)):
            raise ValueError("El gradiente exacto debe tener forma (n,2)")
        e0 += 2*area*np.sum(wref*(_datos(exacta, xq)-uh)**2)
        e1 += 2*area*np.sum(wref*np.sum((grad-duh)**2, axis=1))
    return np.sqrt(e0), np.sqrt(e1), np.sqrt(e0+e1)


def malla_cuadrado(n):
    """n divisiones por lado; diagonal de abajo izquierda a arriba derecha."""
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n debe ser un entero positivo")
    xy = np.linspace(0, 1, n+1)
    p = np.array([(x, y) for y in xy for x in xy])
    t = []
    for j in range(n):
        for i in range(n):
            a = j*(n+1)+i
            b, c, d = a+1, a+n+1, a+n+2
            t.extend([(a, b, d), (a, d, c)])
    return p, np.array(t, dtype=int)


def malla_centro():
    p = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]])
    t = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    return p, t


def exacta(x, y):
    return x*(1-x)*y*(1-y)


def carga(x, y):
    return 2*(x*(1-x)+y*(1-y))


def gradiente(x, y):
    return np.column_stack(((1-2*x)*y*(1-y), x*(1-x)*(1-2*y)))


def verificar():
    import math
    # Comprueba los grados exactos usados para cargas y errores.
    for orden, grado in ((3, 4), (5, 8)):
        lam, w = cuadratura_triangulo(orden)
        for i in range(grado+1):
            for j in range(grado+1-i):
                integral = math.factorial(i)*math.factorial(j)/math.factorial(i+j+2)
                np.testing.assert_allclose(w @ (lam[:, 1]**i*lam[:, 2]**j),
                                           integral, atol=1e-14, rtol=1e-13)
    pref = np.array([[0., 0.], [1., 0.], [0., 1.]])
    _, Fref = ensamblar(pref, np.array([[0, 1, 2]]), lambda x, y: x)
    np.testing.assert_allclose(Fref, [1/24, 1/12, 1/24], atol=1e-13)
    p0, t0 = malla_cuadrado(1)
    np.testing.assert_allclose(resolver(p0, t0, lambda x, y: 1), 0, atol=1e-13)
    p, t = malla_centro()
    area, G = geometria(p[t[0]])
    np.testing.assert_allclose(area, 0.25)
    np.testing.assert_allclose(G, [[-1, -1], [1, -1], [0, 2]], atol=1e-13)
    A, F = ensamblar(p, t, lambda x, y: 1.0)
    esperado = np.eye(5)
    esperado[:4, 4] = esperado[4, :4] = -1
    esperado[4, 4] = 4
    np.testing.assert_allclose(A, esperado, atol=1e-13)
    np.testing.assert_allclose(F, [1/6, 1/6, 1/6, 1/6, 1/3], atol=1e-13)
    np.testing.assert_allclose(A @ np.ones(5), 0, atol=1e-13)
    np.testing.assert_allclose(resolver(p, t, lambda x, y: 1),
                               [0, 0, 0, 0, 1/12], atol=1e-13)
    # Orientación inversa y permutación local: el sistema global no cambia.
    Ar, Fr = ensamblar(p, t[:, [0, 2, 1]], lambda x, y: 1.0)
    np.testing.assert_allclose(Ar, A, atol=1e-13)
    np.testing.assert_allclose(Fr, F, atol=1e-13)
    # Reproducción de una solución afín con Dirichlet no homogéneo.
    p, t = malla_cuadrado(4)
    af = lambda x, y: 1+2*x-3*y
    U = resolver(p, t, lambda x, y: 0, valor=af)
    np.testing.assert_allclose(U, af(p[:, 0], p[:, 1]), atol=1e-12)
    e = errores(p, t, U, af, lambda x, y: np.tile([2., -3.], (len(x), 1)))
    assert max(e) < 1e-12
    # Contorno mixto: u=x, Dirichlet en x=0 y flujo normal 1 en x=1.
    D = np.flatnonzero(p[:, 0] == 0)
    bordes = aristas_frontera(t)
    derecha = np.array([e for e in bordes if np.all(p[e, 0] == 1)])
    U = resolver(p, t, lambda x, y: 0, dirichlet=D,
                 neumann=derecha, g=lambda x, y: 1)
    np.testing.assert_allclose(U, p[:, 0], atol=1e-12)
    # Coercividad del sistema reducido y errores de la solución fabricada.
    anteriores = None
    for n in (4, 8, 16):
        p, t = malla_cuadrado(n)
        U = resolver(p, t, carga)
        A, F = ensamblar(p, t, carga)
        D = np.unique(aristas_frontera(t))
        I = np.setdiff1d(np.arange(len(p)), D)
        np.linalg.cholesky(A[np.ix_(I, I)])
        np.testing.assert_allclose((A @ U-F)[I], 0, atol=1e-12)
        E = errores(p, t, U, exacta, gradiente)
        if anteriores is not None:
            assert 3.5 < anteriores[0]/E[0] < 4.5
            assert 1.8 < anteriores[1]/E[1] < 2.2
        anteriores = E
    try:
        geometria([[0, 0], [1, 0], [2, 0]])
    except ValueError:
        pass
    else:
        raise AssertionError("Debe rechazarse un triángulo degenerado")
    print("Verificación correcta: geometría, cuadratura, ensamblaje, contorno y errores.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verificar", action="store_true")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.verificar:
        verificar()
    p, t = malla_centro()
    U = resolver(p, t, lambda x, y: 1)
    print("\nCuatro triángulos, f=1; columnas x, y, U:")
    print(np.column_stack((p, U)))
    print("\n n  triangulos   h          error L2       seminorma H1    tasa L2  tasa H1")
    filas, anteriores = [], None
    for n in (4, 8, 16, 32):
        p, t = malla_cuadrado(n)
        U = resolver(p, t, carga)
        e0, e1, _ = errores(p, t, U, exacta, gradiente)
        tasas = (np.nan, np.nan) if anteriores is None else (
            np.log2(anteriores[0]/e0), np.log2(anteriores[1]/e1))
        filas.append((n, len(t), np.sqrt(2)/n, e0, e1, *tasas))
        rt = ["  -  " if np.isnan(v) else f"{v:.3f}" for v in tasas]
        print(f"{n:2d}   {len(t):5d}    {np.sqrt(2)/n:.6f}   {e0:.6e}   "
              f"{e1:.6e}    {rt[0]}    {rt[1]}")
        anteriores = (e0, e1)
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as archivo:
            escritor = csv.writer(archivo)
            escritor.writerow(["n", "triangulos", "h", "error_L2", "seminorma_H1", "tasa_L2", "tasa_H1"])
            for fila in filas:
                escritor.writerow(["" if isinstance(v, float) and np.isnan(v) else v
                                    for v in fila])
        print(f"\nTabla guardada en {args.csv}")


if __name__ == "__main__":
    main()
