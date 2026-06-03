#include <cstddef>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;

// ─────────────────────────────────────────────────────────────────────────────
// Fraction: exact rational arithmetic to avoid floating-point errors
// ─────────────────────────────────────────────────────────────────────────────
struct Fraction {
  int numerator;
  int denominator;

  Fraction(int n = 0, int d = 1) : numerator(n), denominator(d) {
    if (d == 0)
      throw invalid_argument("Denominator cannot be zero");
    simplify();
  }

  void simplify() {
    // keep negative sign on numerator only
    if (denominator < 0) {
      numerator = -numerator;
      denominator = -denominator;
    }
    int g = gcd(abs(numerator), denominator);
    numerator /= g;
    denominator /= g;
  }

  Fraction operator+(const Fraction &f) const {
    return Fraction(numerator * f.denominator + f.numerator * denominator,
                    denominator * f.denominator);
  }
  Fraction operator-(const Fraction &f) const {
    return Fraction(numerator * f.denominator - f.numerator * denominator,
                    denominator * f.denominator);
  }
  Fraction operator*(const Fraction &f) const {
    return Fraction(numerator * f.numerator, denominator * f.denominator);
  }
  Fraction operator/(const Fraction &f) const {
    return Fraction(numerator * f.denominator, denominator * f.numerator);
  }

  bool operator>(const Fraction &f) const {
    return numerator * f.denominator > f.numerator * denominator;
  }
  bool operator<(const Fraction &f) const {
    return numerator * f.denominator < f.numerator * denominator;
  }
  bool operator==(const Fraction &f) const {
    return numerator == f.numerator && denominator == f.denominator;
  }
  bool operator>=(const Fraction &f) const { return !(*this < f); }
  bool operator<=(const Fraction &f) const { return !(*this > f); }
  bool operator!=(const Fraction &f) const { return !(*this == f); }

  // prints as "3" if denominator is 1, otherwise "3/4"
  friend ostream &operator<<(ostream &os, const Fraction &f) {
    if (f.denominator == 1)
      os << f.numerator;
    else
      os << f.numerator << "/" << f.denominator;
    return os;
  }
};

// ─────────────────────────────────────────────────────────────────────────────
// custom_matrix: row-major flat storage using Fraction for exact arithmetic
// ─────────────────────────────────────────────────────────────────────────────
struct custom_matrix {
  size_t rows;
  size_t columns;
  vector<Fraction> matrix;

  // zero matrix
  custom_matrix(size_t r, size_t c) : rows(r), columns(c), matrix(r * c, 0) {}

  // pre-filled from initializer list, laid out row by row:
  //   custom_matrix(2, 2, {1, 2,
  //                        3, 4});
  custom_matrix(size_t r, size_t c, initializer_list<Fraction> vals)
      : rows(r), columns(c), matrix(vals) {
    if (vals.size() != r * c)
      throw invalid_argument(
          "Number of values doesn't match matrix dimensions");
  }

  // bounds-checked mutable access
  Fraction &operator()(size_t r, size_t c) {
    if (r >= rows || c >= columns)
      throw out_of_range("Matrix index out of bounds!");
    return matrix[(r * columns) + c];
  }

  // bounds-checked read-only access (needed for const matrices)
  const Fraction &operator()(size_t r, size_t c) const {
    if (r >= rows || c >= columns)
      throw out_of_range("Matrix index out of bounds!");
    return matrix[(r * columns) + c];
  }
};

// print each row on its own line: [ a, b, c ]
ostream &operator<<(ostream &os, const custom_matrix &M) {
  for (size_t i = 0; i < M.rows; i++) {
    os << "[ ";
    for (size_t j = 0; j < M.columns; j++) {
      os << M.matrix[i * M.columns + j];
      if (j < M.columns - 1)
        os << ", ";
    }
    os << " ]\n";
  }
  return os;
}

// ─────────────────────────────────────────────────────────────────────────────
// Matrix operations
// ─────────────────────────────────────────────────────────────────────────────

custom_matrix scalar_multiply(const custom_matrix &M, Fraction s) {
  custom_matrix Mr = M;
  for (size_t i = 0; i < Mr.rows; i++)
    for (size_t j = 0; j < Mr.columns; j++)
      Mr(i, j) = Mr(i, j) * s;
  return Mr;
}

custom_matrix matrix_addition(const custom_matrix &M1,
                              const custom_matrix &M2) {
  if (M1.rows != M2.rows || M1.columns != M2.columns)
    throw invalid_argument("Dimensions must match for addition");
  custom_matrix Mr(M1.rows, M1.columns);
  for (size_t i = 0; i < Mr.rows; i++)
    for (size_t j = 0; j < Mr.columns; j++)
      Mr(i, j) = M1(i, j) + M2(i, j);
  return Mr;
}

// (a x b)(b x c) = (a x c) via dot products
custom_matrix matrix_multiplication(const custom_matrix &Mleft,
                                    const custom_matrix &Mright) {
  if (Mleft.columns != Mright.rows)
    throw invalid_argument("For matrix axb and cxd, b must equal c");
  custom_matrix Mr(Mleft.rows, Mright.columns);
  for (size_t output_row = 0; output_row < Mr.rows; output_row++)
    for (size_t output_col = 0; output_col < Mr.columns; output_col++) {
      Fraction dot_value;
      for (size_t dot_position = 0; dot_position < Mleft.columns;
           dot_position++)
        dot_value = dot_value + (Mleft(output_row, dot_position) *
                                 Mright(dot_position, output_col));
      Mr(output_row, output_col) = dot_value;
    }
  return Mr;
}

// glue two matrices side by side: [left | right]
custom_matrix augment(const custom_matrix &Mleft, const custom_matrix &Mright) {
  if (Mleft.rows != Mright.rows)
    throw invalid_argument("Matrices must have same number of rows to augment");
  custom_matrix Mr(Mleft.rows, Mleft.columns + Mright.columns);
  for (size_t i = 0; i < Mleft.rows; i++) {
    for (size_t j = 0; j < Mleft.columns; j++)
      Mr(i, j) = Mleft(i, j);
    for (size_t j = 0; j < Mright.columns; j++)
      Mr(i, Mleft.columns + j) = Mright(i, j);
  }
  return Mr;
}

// extract columns [start, end) from a matrix
custom_matrix slice_columns(const custom_matrix &M, size_t start, size_t end) {
  custom_matrix Mr(M.rows, end - start);
  for (size_t i = 0; i < M.rows; i++)
    for (size_t j = start; j < end; j++)
      Mr(i, j - start) = M(i, j);
  return Mr;
}

// swap rows and columns: entry (i,j) becomes (j,i)
custom_matrix transpose(const custom_matrix &M) {
  custom_matrix Mr(M.columns, M.rows);
  for (size_t i = 0; i < Mr.rows; i++)
    for (size_t j = 0; j < Mr.columns; j++)
      Mr(i, j) = M(j, i);
  return Mr;
}

// ─────────────────────────────────────────────────────────────────────────────
// Elementary row operations
// ─────────────────────────────────────────────────────────────────────────────

void swap_rows(custom_matrix &M, size_t first_row, size_t second_row) {
  for (size_t i = 0; i < M.columns; i++)
    swap(M(first_row, i), M(second_row, i));
}

// result_row = result_row + (scalar * row_to_add)
void add_rows(custom_matrix &M, size_t result_row, size_t row_to_add,
              Fraction scalar = 1) {
  for (size_t i = 0; i < M.columns; i++)
    M(result_row, i) = M(result_row, i) + scalar * M(row_to_add, i);
}

void multiply_rows(custom_matrix &M, size_t row, Fraction scalar = 1) {
  for (size_t i = 0; i < M.columns; i++)
    M(row, i) = scalar * M(row, i);
}

// ─────────────────────────────────────────────────────────────────────────────
// Gauss-Jordan elimination (RREF)
// Returns number of row swaps (for determinant sign).
// scale_factor accumulates all row scalings (for determinant magnitude).
// ─────────────────────────────────────────────────────────────────────────────
int rref(custom_matrix &M, Fraction &scale_factor) {
  scale_factor = 1;
  int swaps = 0;
  size_t pivot_row = 0;
  size_t pivot_col = 0;

  while (pivot_row < M.rows && pivot_col < M.columns) {
    // scan down from pivot_row to find a non-zero entry in this column
    bool found = false;
    size_t swap_target = pivot_row;
    for (size_t i = pivot_row; i < M.rows; i++) {
      if (M(i, pivot_col) != Fraction(0)) {
        swap_target = i;
        found = true;
        break;
      }
    }

    // entire column below current pivot_row is zero — skip to next column
    if (!found) {
      pivot_col++;
      continue;
    }

    // bring the pivot row to the top of the unprocessed block
    if (swap_target != pivot_row) {
      swap_rows(M, swap_target, pivot_row);
      swaps++;
    }

    // scale pivot row so the leading entry becomes 1
    Fraction s = Fraction(1) / M(pivot_row, pivot_col);
    multiply_rows(M, pivot_row, s);
    scale_factor = scale_factor * s;

    // eliminate all other entries in this column (above and below)
    for (size_t i = 0; i < M.rows; i++) {
      if (i != pivot_row && M(i, pivot_col) != Fraction(0)) {
        Fraction multiplier = Fraction(-1) * M(i, pivot_col);
        add_rows(M, i, pivot_row, multiplier);
      }
    }

    pivot_row++;
    pivot_col++;
  }
  return swaps;
}

// convenience overload when scale_factor is not needed
int rref(custom_matrix &M) {
  Fraction dummy;
  return rref(M, dummy);
}

// ─────────────────────────────────────────────────────────────────────────────
// Higher-level operations built on RREF
// ─────────────────────────────────────────────────────────────────────────────

// find A^-1 by reducing [A | I] to [I | A^-1]
custom_matrix inverse(const custom_matrix &M) {
  if (M.rows != M.columns)
    throw invalid_argument("Only square matrices are invertible");

  // build identity matrix
  custom_matrix I(M.rows, M.columns);
  for (size_t i = 0; i < I.rows; i++)
    I(i, i) = 1;

  custom_matrix Mr = augment(M, I);
  rref(Mr);

  // if the left half isn't identity, the matrix is singular
  for (size_t i = 0; i < M.rows; i++)
    if (Mr(i, i) != Fraction(1))
      throw invalid_argument("Matrix is singular, no inverse exists");

  return slice_columns(Mr, M.columns, M.columns * 2);
}

// det(A): product of RREF diagonal, corrected for row scaling and swap sign
Fraction determinant(custom_matrix M) {
  if (M.rows != M.columns)
    throw invalid_argument("Determinant is only defined for square matrices");

  Fraction scale_factor;
  int swaps = rref(M, scale_factor);

  Fraction diag_product = 1;
  for (size_t i = 0; i < M.rows; i++)
    diag_product = diag_product * M(i, i);

  Fraction det = diag_product / scale_factor;
  if (swaps % 2 != 0)
    det = Fraction(-1) * det;
  return det;
}

// solve Ax = b: reduces [A | b] and validates the nature of the solution space
custom_matrix solve(const custom_matrix &A, const custom_matrix &b) {
  if (A.rows != b.rows)
    throw invalid_argument("A and b must have the same number of rows");
  if (b.columns != 1)
    throw invalid_argument("b must be a column vector (nx1)");

  custom_matrix aug = augment(A, b);
  rref(aug);

  // 1. Check for inconsistency: look for a row like [0 0 ... 0 | nonzero]
  for (size_t i = 0; i < aug.rows; i++) {
    bool all_zero = true;
    for (size_t j = 0; j < A.columns; j++) {
      if (aug(i, j) != Fraction(0)) {
        all_zero = false;
        break;
      }
    }
    if (all_zero && aug(i, A.columns) != Fraction(0))
      throw invalid_argument("System is inconsistent, no solution exists");
  }

  // 2. Check for underdetermined system: count actual pivots in the A-portion
  size_t pivot_count = 0;
  for (size_t i = 0; i < aug.rows; i++) {
    bool row_has_pivot = false;
    for (size_t j = 0; j < A.columns; j++) {
      if (aug(i, j) != Fraction(0)) {
        row_has_pivot = true;
        break; // Found the leading 1 for this row
      }
    }
    if (row_has_pivot) {
      pivot_count++;
    }
  }

  if (pivot_count < A.columns) {
    throw invalid_argument(
        "System is underdetermined, infinitely many solutions exist");
  }

  // 3. Extract the unique solution vector
  // Fixes a subtle bug: if a system was overdetermined but consistent (e.g.,
  // 3x2 matrix), slice_columns would accidentally return a 3x1 vector instead
  // of a 2x1 vector.
  custom_matrix x(A.columns, 1);
  for (size_t i = 0; i < A.columns; i++) {
    x(i, 0) = aug(i, A.columns);
  }

  return x;
}
// ─────────────────────────────────────────────────────────────────────────────
// CLI helpers
// ─────────────────────────────────────────────────────────────────────────────

// parse "3", "-2", or "3/4" into a Fraction
Fraction parse_fraction(const string &s) {
  size_t slash = s.find('/');
  if (slash == string::npos)
    return Fraction(stoi(s));
  return Fraction(stoi(s.substr(0, slash)), stoi(s.substr(slash + 1)));
}

// prompt the user to fill in a matrix entry by entry
custom_matrix input_matrix(const string &name) {
  size_t rows, cols;
  cout << "  " << name << " rows: ";
  cin >> rows;
  cout << "  " << name << " columns: ";
  cin >> cols;
  cin.ignore(); // consume the leftover newline after reading cols
  cout << "  Enter values row by row (e.g. 1 2/3 -4):\n";

  custom_matrix M(rows, cols);
  for (size_t i = 0; i < rows; i++) {
    while (true) {
      cout << "  Row " << i + 1 << ": ";
      string line;
      getline(cin, line);

      // split the line into tokens
      vector<string> tokens;
      istringstream stream(line);
      string token;
      while (stream >> token)
        tokens.push_back(token);

      // re-prompt if wrong number of values
      if (tokens.size() != cols) {
        cout << "  Expected " << cols << " values, got " << tokens.size()
             << ". Try again.\n";
        continue;
      }

      // parse and fill the row
      try {
        for (size_t j = 0; j < cols; j++)
          M(i, j) = parse_fraction(tokens[j]);
        break; // row accepted, move to next
      } catch (const exception &e) {
        cout << "  Bad value: " << e.what() << ". Try again.\n";
      }
    }
  }
  return M;
}

void print_menu() {
  cout << "\n=== Linear Algebra Calculator ===\n";
  cout << "  1. RREF\n";
  cout << "  2. Determinant\n";
  cout << "  3. Inverse\n";
  cout << "  4. Solve system Ax = b\n";
  cout << "  5. Matrix multiply\n";
  cout << "  6. Matrix add\n";
  cout << "  7. Scalar multiply\n";
  cout << "  8. Transpose\n";
  cout << "  0. Exit\n";
  cout << "Choose: ";
}

// ─────────────────────────────────────────────────────────────────────────────
// Main
// ─────────────────────────────────────────────────────────────────────────────
int main() {
  int choice;
  while (true) {
    print_menu();
    cin >> choice;
    cout << "\n";

    try {
      if (choice == 0) {
        break;
      } else if (choice == 1) {
        custom_matrix M = input_matrix("M");
        rref(M);
        cout << "\nRREF:\n" << M;

      } else if (choice == 2) {
        custom_matrix M = input_matrix("M");
        cout << "\ndet(M) = " << determinant(M) << "\n";

      } else if (choice == 3) {
        custom_matrix M = input_matrix("M");
        cout << "\nM^-1:\n" << inverse(M);

      } else if (choice == 4) {
        // b is entered as an nx1 matrix
        custom_matrix A = input_matrix("A");
        custom_matrix b = input_matrix("b (enter as a single column)");
        cout << "\nSolution x:\n" << solve(A, b);

      } else if (choice == 5) {
        custom_matrix A = input_matrix("A");
        custom_matrix B = input_matrix("B");
        cout << "\nA * B:\n" << matrix_multiplication(A, B);

      } else if (choice == 6) {
        custom_matrix A = input_matrix("A");
        custom_matrix B = input_matrix("B");
        cout << "\nA + B:\n" << matrix_addition(A, B);

      } else if (choice == 7) {
        custom_matrix M = input_matrix("M");
        string s;
        cout << "  Scalar (e.g. 3 or 1/2): ";
        cin >> s;
        cout << "\ns * M:\n" << scalar_multiply(M, parse_fraction(s));

      } else if (choice == 8) {
        custom_matrix M = input_matrix("M");
        cout << "\nM^T:\n" << transpose(M);

      } else {
        cout << "Invalid choice, try again.\n";
      }
    } catch (const exception &e) {
      cout << "Error: " << e.what() << "\n";
    }
  }
  return 0;
}
