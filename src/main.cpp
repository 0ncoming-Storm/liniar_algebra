#include <cassert>
#include <cstddef>
#include <initializer_list>
#include <iostream>
#include <limits>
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
  int64_t numerator;
  int64_t denominator;

  constexpr Fraction(int64_t n = 0, int64_t d = 1)
      : numerator(n), denominator(d) {
    if (d == 0) {
      throw invalid_argument("Denominator cannot be zero");
    }
    simplify();
  }

  constexpr void simplify() {
    if (denominator < 0) {
      numerator = -numerator;
      denominator = -denominator;
    }
    int64_t g = std::gcd(std::abs(numerator), denominator);
    numerator /= g;
    denominator /= g;
  }

  constexpr Fraction operator+(Fraction f) const {
    return Fraction(numerator * f.denominator + f.numerator * denominator,
                    denominator * f.denominator);
  }

  constexpr Fraction operator-(Fraction f) const {
    return Fraction(numerator * f.denominator - f.numerator * denominator,
                    denominator * f.denominator);
  }

  constexpr Fraction operator*(Fraction f) const {
    return Fraction(numerator * f.numerator, denominator * f.denominator);
  }

  constexpr Fraction operator/(Fraction f) const {
    if (f.numerator == 0)
      throw invalid_argument("Division by zero");
    return Fraction(numerator * f.denominator, denominator * f.numerator);
  }

  constexpr auto operator<=>(const Fraction &f) const {
    return numerator * f.denominator <=> f.numerator * denominator;
  }

  constexpr bool operator==(const Fraction &f) const {
    return numerator == f.numerator && denominator == f.denominator;
  }

  friend ostream &operator<<(ostream &os, Fraction f) {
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

  constexpr custom_matrix(size_t r, size_t c)
      : rows(r), columns(c), matrix(r * c, Fraction{0}) {}

  constexpr custom_matrix(size_t r, size_t c, initializer_list<Fraction> vals)
      : rows(r), columns(c), matrix(vals) {
    if (vals.size() != r * c) {
      throw invalid_argument(
          "Number of values doesn't match matrix dimensions");
    }
  }

  // Unchecked Fast Access (For core math algorithms)
  constexpr Fraction &operator()(size_t r, size_t c) {
    assert(r < rows && c < columns && "Matrix index out of bounds!");
    return matrix[r * columns + c];
  }

  constexpr const Fraction &operator()(size_t r, size_t c) const {
    assert(r < rows && c < columns && "Matrix index out of bounds!");
    return matrix[r * columns + c];
  }

  // Checked Safe Access (For UI, printing, and external bounds validation)
  constexpr Fraction &at(size_t r, size_t c) {
    if (r >= rows || c >= columns) {
      throw out_of_range("Matrix index out of bounds!");
    }
    return matrix[r * columns + c];
  }

  constexpr const Fraction &at(size_t r, size_t c) const {
    if (r >= rows || c >= columns) {
      throw out_of_range("Matrix index out of bounds!");
    }
    return matrix[r * columns + c];
  }
};

// Prints matrix using safe bound-checked methods
ostream &operator<<(ostream &os, const custom_matrix &M) {
  for (size_t i = 0; i < M.rows; i++) {
    os << "  [ ";
    for (size_t j = 0; j < M.columns; j++) {
      os << M.at(i, j);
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

custom_matrix matrix_multiplication(const custom_matrix &Mleft,
                                    const custom_matrix &Mright) {
  if (Mleft.columns != Mright.rows)
    throw invalid_argument("For matrix axb and cxd, b must equal c");
  custom_matrix Mr(Mleft.rows, Mright.columns);
  for (size_t output_row = 0; output_row < Mr.rows; output_row++) {
    for (size_t output_col = 0; output_col < Mr.columns; output_col++) {
      Fraction dot_value;
      for (size_t dot_position = 0; dot_position < Mleft.columns;
           dot_position++) {
        dot_value = dot_value + (Mleft(output_row, dot_position) *
                                 Mright(dot_position, output_col));
      }
      Mr(output_row, output_col) = dot_value;
    }
  }
  return Mr;
}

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

custom_matrix slice_columns(const custom_matrix &M, size_t start, size_t end) {
  custom_matrix Mr(M.rows, end - start);
  for (size_t i = 0; i < M.rows; i++)
    for (size_t j = start; j < end; j++)
      Mr.at(i, j - start) =
          M.at(i, j); // Safe access used at cross-boundary slice
  return Mr;
}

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
// ─────────────────────────────────────────────────────────────────────────────
int rref(custom_matrix &M, Fraction &scale_factor) {
  scale_factor = 1;
  int swaps = 0;
  size_t pivot_row = 0;
  size_t pivot_col = 0;

  while (pivot_row < M.rows && pivot_col < M.columns) {
    bool found = false;
    size_t swap_target = pivot_row;
    for (size_t i = pivot_row; i < M.rows; i++) {
      if (M(i, pivot_col) != Fraction(0)) {
        swap_target = i;
        found = true;
        break;
      }
    }

    if (!found) {
      pivot_col++;
      continue;
    }

    if (swap_target != pivot_row) {
      swap_rows(M, swap_target, pivot_row);
      swaps++;
    }

    Fraction s = Fraction(1) / M(pivot_row, pivot_col);
    multiply_rows(M, pivot_row, s);
    scale_factor = scale_factor * s;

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

int rref(custom_matrix &M) {
  Fraction dummy;
  return rref(M, dummy);
}

custom_matrix inverse(const custom_matrix &M) {
  if (M.rows != M.columns)
    throw invalid_argument("Only square matrices are invertible");

  custom_matrix I(M.rows, M.columns);
  for (size_t i = 0; i < I.rows; i++)
    I(i, i) = 1;

  custom_matrix Mr = augment(M, I);
  rref(Mr);

  for (size_t i = 0; i < M.rows; i++)
    if (Mr(i, i) != Fraction(1))
      throw invalid_argument("Matrix is singular, no inverse exists");

  return slice_columns(Mr, M.columns, M.columns * 2);
}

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

custom_matrix solve(const custom_matrix &A, const custom_matrix &B) {
  if (A.rows != B.rows)
    throw invalid_argument("A and b must have the same number of rows");
  if (B.columns != 1)
    throw invalid_argument("b must be a column vector (nx1)");

  custom_matrix aug = augment(A, B);
  rref(aug);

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

  size_t pivot_count = 0;
  for (size_t i = 0; i < aug.rows; i++) {
    bool row_has_pivot = false;
    for (size_t j = 0; j < A.columns; j++) {
      if (aug(i, j) != Fraction(0)) {
        row_has_pivot = true;
        break;
      }
    }
    if (row_has_pivot)
      pivot_count++;
  }

  if (pivot_count < A.columns) {
    throw invalid_argument(
        "System is underdetermined, infinitely many solutions exist");
  }

  custom_matrix x(A.columns, 1);
  for (size_t i = 0; i < A.columns; i++) {
    x(i, 0) = aug(i, A.columns);
  }

  return x;
}

// ─────────────────────────────────────────────────────────────────────────────
// UI & CLI Helpers
// ─────────────────────────────────────────────────────────────────────────────

void clear_terminal() {
  // Cross-platform modern terminal clearing via standard ANSI codes
  cout << "\033[2J\033[1;1H" << flush;
}

void wait_for_keypress() {
  cout << "\nPress [Enter] to return to the menu...";
  cin.ignore(numeric_limits<streamsize>::max(), '\n');
  string dummy;
  getline(cin, dummy);
}

Fraction parse_fraction(const string &s) {
  size_t slash = s.find('/');
  if (slash == string::npos)
    return Fraction(stoll(s)); // Upgraded to stoll for int64_t alignment
  return Fraction(stoll(s.substr(0, slash)), stoll(s.substr(slash + 1)));
}

// Displays real-time state of the matrix layout during active element
// generation
void print_partial_matrix(const custom_matrix &M, size_t current_row) {
  cout << "  Current Matrix Layout:\n";
  for (size_t i = 0; i < M.rows; i++) {
    cout << "  [ ";
    for (size_t j = 0; j < M.columns; j++) {
      if (i < current_row) {
        cout << M.at(i, j); // Safe access used at UI boundary
      } else {
        cout << "."; // Blank placeholder for incomplete data blocks
      }
      if (j < M.columns - 1)
        cout << ", ";
    }
    cout << " ]\n";
  }
  cout << "\n";
}

custom_matrix input_matrix(const string &name) {
  size_t rows = 0, cols = 0;

  while (true) {
    clear_terminal();
    cout << "=== Define Matrix: " << name << " ===\n";
    cout << "  Enter number of rows: ";
    if (cin >> rows && rows > 0)
      break;
    cout << "  Invalid dimension. Try again.\n";
    cin.clear();
    cin.ignore(numeric_limits<streamsize>::max(), '\n');
  }

  while (true) {
    cout << "  Enter number of columns: ";
    if (cin >> cols && cols > 0)
      break;
    cout << "  Invalid dimension. Try again.\n";
    cin.clear();
    cin.ignore(numeric_limits<streamsize>::max(), '\n');
  }
  cin.ignore(numeric_limits<streamsize>::max(), '\n');

  custom_matrix M(rows, cols);

  for (size_t i = 0; i < rows; i++) {
    while (true) {
      clear_terminal();
      cout << "=== Populating Matrix: " << name << " (" << rows << "x" << cols
           << ") ===\n";
      print_partial_matrix(M, i);
      cout << "  Enter Row " << i + 1 << " (" << cols
           << " items separated by space, e.g. 1 2/3 -4):\n  > ";

      string line;
      getline(cin, line);
      istringstream stream(line);
      vector<string> tokens;
      string token;
      while (stream >> token)
        tokens.push_back(token);

      if (tokens.size() != cols) {
        cout << "\n  [Error]: Expected " << cols << " numbers, got "
             << tokens.size() << ". Press Enter to retry.";
        getline(cin, line);
        continue;
      }

      try {
        for (size_t j = 0; j < cols; j++) {
          M.at(i, j) = parse_fraction(tokens[j]); // Safe UI interaction layer
        }
        break;
      } catch (const exception &e) {
        cout << "\n  [Error]: Parse failed (" << e.what()
             << "). Press Enter to retry.";
        getline(cin, line);
      }
    }
  }

  clear_terminal();
  cout << "=== Confirmed Matrix: " << name << " ===\n";
  print_partial_matrix(M, rows);
  return M;
}

void print_menu() {
  clear_terminal();
  cout << "=================================\n";
  cout << "   Linear Algebra Calculator     \n";
  cout << "=================================\n";
  cout << "  1. RREF (Row Reduced Echelon)\n";
  cout << "  2. Determinant\n";
  cout << "  3. Inverse\n";
  cout << "  4. Solve System (Ax = b)\n";
  cout << "  5. Matrix Multiplication\n";
  cout << "  6. Matrix Addition\n";
  cout << "  7. Scalar Multiplication\n";
  cout << "  8. Transpose\n";
  cout << "  0. Exit\n";
  cout << "---------------------------------\n";
  cout << "Choose an option: ";
}

// ─────────────────────────────────────────────────────────────────────────────
// Main Loop
// ─────────────────────────────────────────────────────────────────────────────
int main() {
  int choice;
  while (true) {
    print_menu();

    if (!(cin >> choice)) {
      cin.clear();
      cin.ignore(numeric_limits<streamsize>::max(), '\n');
      continue;
    }
    cout << "\n";

    try {
      if (choice == 0) {
        clear_terminal();
        cout << "Goodbye!\n";
        break;
      }

      if (choice == 1) {
        custom_matrix M = input_matrix("M");
        rref(M);
        cout << "\nCalculated RREF Result:\n" << M;
        wait_for_keypress();
      } else if (choice == 2) {
        custom_matrix M = input_matrix("M");
        cout << "\ndet(M) = " << determinant(M) << "\n";
        wait_for_keypress();
      } else if (choice == 3) {
        custom_matrix M = input_matrix("M");
        cout << "\nInverse Matrix (M^-1):\n" << inverse(M);
        wait_for_keypress();
      } else if (choice == 4) {
        custom_matrix A = input_matrix("A");
        custom_matrix b = input_matrix("b (Column Vector)");
        cout << "\nComputed Unique Solution x:\n" << solve(A, b);
        wait_for_keypress();
      } else if (choice == 5) {
        custom_matrix A = input_matrix("A");
        custom_matrix B = input_matrix("B");
        cout << "\nProduct Result (A * B):\n" << matrix_multiplication(A, B);
        wait_for_keypress();
      } else if (choice == 6) {
        custom_matrix A = input_matrix("A");
        custom_matrix B = input_matrix("B");
        cout << "\nSum Result (A + B):\n" << matrix_addition(A, B);
        wait_for_keypress();
      } else if (choice == 7) {
        custom_matrix M = input_matrix("M");
        string s;
        cout << "  Enter Scalar factor (e.g. 3 or 1/2): ";
        cin >> s;
        cout << "\nScaled Matrix (s * M):\n"
             << scalar_multiply(M, parse_fraction(s));
        wait_for_keypress();
      } else if (choice == 8) {
        custom_matrix M = input_matrix("M");
        cout << "\nTransposed Matrix (M^T):\n" << transpose(M);
        wait_for_keypress();
      } else {
        cout << "Invalid choice! Press Enter to try again...";
        cin.ignore(numeric_limits<streamsize>::max(), '\n');
        string dummy;
        getline(cin, dummy);
      }
    } catch (const exception &e) {
      cout << "\n[Execution Error]: " << e.what() << "\n";
      wait_for_keypress();
    }
  }
  return 0;
}
