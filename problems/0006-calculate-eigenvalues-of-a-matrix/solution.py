def calculate_eigenvalues(matrix: list[list[float|int]]) -> list[float]:
    # always a 2 by 2 so
    trace = sum([row[i] for i, row in enumerate(matrix)])
    det = matrix[1][1]*matrix[0][0] - matrix[0][1]*matrix[1][0]
    D = pow(trace, 2) - 4*det
   
    x1 = (trace + pow(D, 0.5))/(2)
    x2 = (trace - pow(D, 0.5))/(2)
    eigenvalues = [x1, x2]
    return eigenvalues