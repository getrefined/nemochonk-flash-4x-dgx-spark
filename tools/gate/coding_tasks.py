"""120 small Python programming tasks for tools/gate/coding.py. Written for this repo; no external benchmark text.

Each task: id, entry (the function or class name the tests call), prompt (the full specification
shown to the model), tests (hidden assert lines, run after the answer), solution (a reference
answer; every reference passes its tests in the sandbox, and a do-nothing stub fails them).
"""
import textwrap


def _d(text: str) -> str:
    return textwrap.dedent(text).strip("\n") + "\n"


TASKS = [
    dict(id="c001", entry="sum_of_evens",
         prompt="Write a Python function `sum_of_evens(xs: list[int]) -> int` that returns the sum of the even "
                "numbers in `xs` (negative even numbers count). Return 0 for an empty list or a list with no "
                "even numbers.",
         tests=_d("""
             assert sum_of_evens([1, 2, 3, 4]) == 6
             assert sum_of_evens([]) == 0
             assert sum_of_evens([1, 3, 5]) == 0
             assert sum_of_evens([-2, -3, 10]) == 8
             assert sum_of_evens([0]) == 0
         """),
         solution=_d("""
             def sum_of_evens(xs):
                 return sum(x for x in xs if x % 2 == 0)
         """)),
    dict(id="c002", entry="reverse_words",
         prompt="Write a Python function `reverse_words(s: str) -> str` that returns the words of `s` in reverse "
                "order, joined by single spaces. Words are separated by one or more whitespace characters; "
                "leading and trailing whitespace is dropped. An empty or all-whitespace string gives ''.",
         tests=_d("""
             assert reverse_words("hello world") == "world hello"
             assert reverse_words("  a   b c ") == "c b a"
             assert reverse_words("") == ""
             assert reverse_words("   ") == ""
             assert reverse_words("one") == "one"
         """),
         solution=_d("""
             def reverse_words(s):
                 return " ".join(reversed(s.split()))
         """)),
    dict(id="c003", entry="is_palindrome",
         prompt="Write a Python function `is_palindrome(s: str) -> bool` that returns True if `s` reads the same "
                "forwards and backwards when only its letters and digits are considered and case is ignored. "
                "The empty string is a palindrome.",
         tests=_d("""
             assert is_palindrome("A man, a plan, a canal: Panama") is True
             assert is_palindrome("race a car") is False
             assert is_palindrome("") is True
             assert is_palindrome("No 'x' in Nixon") is True
             assert is_palindrome("ab") is False
             assert is_palindrome("12321") is True
         """),
         solution=_d("""
             def is_palindrome(s):
                 t = [c.lower() for c in s if c.isalnum()]
                 return t == t[::-1]
         """)),
    dict(id="c004", entry="fizzbuzz",
         prompt="Write a Python function `fizzbuzz(n: int) -> list[str]` that returns a list of strings for the "
                "numbers 1 to n inclusive: 'FizzBuzz' for multiples of 15, 'Fizz' for other multiples of 3, "
                "'Buzz' for other multiples of 5, and the number itself as a string otherwise. For n <= 0 "
                "return an empty list.",
         tests=_d("""
             assert fizzbuzz(5) == ["1", "2", "Fizz", "4", "Buzz"]
             assert fizzbuzz(15)[-1] == "FizzBuzz"
             assert fizzbuzz(0) == []
             assert len(fizzbuzz(100)) == 100
             assert fizzbuzz(10)[8] == "Fizz"
         """),
         solution=_d("""
             def fizzbuzz(n):
                 out = []
                 for i in range(1, n + 1):
                     if i % 15 == 0:
                         out.append("FizzBuzz")
                     elif i % 3 == 0:
                         out.append("Fizz")
                     elif i % 5 == 0:
                         out.append("Buzz")
                     else:
                         out.append(str(i))
                 return out
         """)),
    dict(id="c005", entry="char_frequency",
         prompt="Write a Python function `char_frequency(s: str) -> dict[str, int]` that returns a dictionary "
                "mapping each character of `s` to the number of times it occurs. Case matters and spaces are "
                "counted like any other character. An empty string gives an empty dictionary.",
         tests=_d("""
             assert char_frequency("hello") == {"h": 1, "e": 1, "l": 2, "o": 1}
             assert char_frequency("") == {}
             assert char_frequency("aA a") == {"a": 2, "A": 1, " ": 1}
             assert char_frequency("zzz") == {"z": 3}
         """),
         solution=_d("""
             def char_frequency(s):
                 out = {}
                 for c in s:
                     out[c] = out.get(c, 0) + 1
                 return out
         """)),
    dict(id="c006", entry="gcd",
         prompt="Write a Python function `gcd(a: int, b: int) -> int` that returns the greatest common divisor of "
                "two integers without using math.gcd. The result is always non-negative; gcd(0, 0) is 0 and "
                "gcd(a, 0) is abs(a). Negative inputs are allowed.",
         tests=_d("""
             assert gcd(12, 18) == 6
             assert gcd(0, 0) == 0
             assert gcd(-4, 6) == 2
             assert gcd(7, 0) == 7
             assert gcd(0, -9) == 9
             assert gcd(17, 5) == 1
         """),
         solution=_d("""
             def gcd(a, b):
                 a, b = abs(a), abs(b)
                 while b:
                     a, b = b, a % b
                 return a
         """)),
    dict(id="c007", entry="is_prime",
         prompt="Write a Python function `is_prime(n: int) -> bool` that returns True if `n` is a prime number. "
                "Numbers below 2, including negative numbers, are not prime. It must handle n up to 10**9 "
                "quickly (trial division up to the square root is fine).",
         tests=_d("""
             assert is_prime(2) is True
             assert is_prime(1) is False
             assert is_prime(0) is False
             assert is_prime(-7) is False
             assert is_prime(97) is True
             assert is_prime(100) is False
             assert is_prime(999999937) is True
             assert is_prime(999999938) is False
         """),
         solution=_d("""
             def is_prime(n):
                 if n < 2:
                     return False
                 if n % 2 == 0:
                     return n == 2
                 i = 3
                 while i * i <= n:
                     if n % i == 0:
                         return False
                     i += 2
                 return True
         """)),
    dict(id="c008", entry="primes_up_to",
         prompt="Write a Python function `primes_up_to(n: int) -> list[int]` that returns all prime numbers less "
                "than or equal to `n`, in increasing order. For n < 2 return an empty list.",
         tests=_d("""
             assert primes_up_to(10) == [2, 3, 5, 7]
             assert primes_up_to(1) == []
             assert primes_up_to(2) == [2]
             assert primes_up_to(30) == [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
             assert len(primes_up_to(10000)) == 1229
         """),
         solution=_d("""
             def primes_up_to(n):
                 if n < 2:
                     return []
                 sieve = [True] * (n + 1)
                 sieve[0] = sieve[1] = False
                 for i in range(2, int(n ** 0.5) + 1):
                     if sieve[i]:
                         for j in range(i * i, n + 1, i):
                             sieve[j] = False
                 return [i for i, p in enumerate(sieve) if p]
         """)),
    dict(id="c009", entry="flatten",
         prompt="Write a Python function `flatten(xs: list) -> list` that flattens an arbitrarily nested list of "
                "lists into a single flat list, keeping the left-to-right order of the non-list elements. Only "
                "`list` objects are flattened; tuples, strings and other values are kept as they are.",
         tests=_d("""
             assert flatten([1, [2, [3, [4]], 5]]) == [1, 2, 3, 4, 5]
             assert flatten([]) == []
             assert flatten([[], [[]]]) == []
             assert flatten(["ab", (1, 2), [3]]) == ["ab", (1, 2), 3]
             assert flatten([[[["x"]]]]) == ["x"]
         """),
         solution=_d("""
             def flatten(xs):
                 out = []
                 for x in xs:
                     if isinstance(x, list):
                         out.extend(flatten(x))
                     else:
                         out.append(x)
                 return out
         """)),
    dict(id="c010", entry="chunk",
         prompt="Write a Python function `chunk(xs: list, size: int) -> list[list]` that splits `xs` into "
                "consecutive pieces of length `size`; the last piece may be shorter. An empty list gives []. "
                "If size is less than 1, raise ValueError.",
         tests=_d("""
             assert chunk([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
             assert chunk([], 3) == []
             assert chunk([1, 2], 5) == [[1, 2]]
             assert chunk([1, 2, 3], 1) == [[1], [2], [3]]
             try:
                 chunk([1], 0)
                 raise AssertionError("expected ValueError")
             except ValueError:
                 pass
         """),
         solution=_d("""
             def chunk(xs, size):
                 if size < 1:
                     raise ValueError("size must be >= 1")
                 return [xs[i:i + size] for i in range(0, len(xs), size)]
         """)),
    dict(id="c011", entry="merge_intervals",
         prompt="Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, "
                "int]]` that merges overlapping closed intervals (start <= end). Intervals that touch, such as "
                "(1, 3) and (3, 5), are merged. The input may be unsorted. Return the merged intervals as "
                "tuples sorted by start.",
         tests=_d("""
             assert merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]) == [(1, 6), (8, 10), (15, 18)]
             assert merge_intervals([(1, 3), (3, 5)]) == [(1, 5)]
             assert merge_intervals([]) == []
             assert merge_intervals([(5, 7), (1, 2)]) == [(1, 2), (5, 7)]
             assert merge_intervals([(1, 10), (2, 3), (4, 5)]) == [(1, 10)]
         """),
         solution=_d("""
             def merge_intervals(intervals):
                 out = []
                 for s, e in sorted(intervals):
                     if out and s <= out[-1][1]:
                         out[-1] = (out[-1][0], max(out[-1][1], e))
                     else:
                         out.append((s, e))
                 return out
         """)),
    dict(id="c012", entry="roman_to_int",
         prompt="Write a Python function `roman_to_int(s: str) -> int` that converts a valid upper-case Roman "
                "numeral (I, V, X, L, C, D, M with the usual subtractive forms IV, IX, XL, XC, CD, CM) to an "
                "integer between 1 and 3999.",
         tests=_d("""
             assert roman_to_int("III") == 3
             assert roman_to_int("IV") == 4
             assert roman_to_int("IX") == 9
             assert roman_to_int("LVIII") == 58
             assert roman_to_int("MCMXCIV") == 1994
             assert roman_to_int("MMMCMXCIX") == 3999
         """),
         solution=_d("""
             def roman_to_int(s):
                 v = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
                 total = 0
                 for i, c in enumerate(s):
                     if i + 1 < len(s) and v[c] < v[s[i + 1]]:
                         total -= v[c]
                     else:
                         total += v[c]
                 return total
         """)),
    dict(id="c013", entry="int_to_roman",
         prompt="Write a Python function `int_to_roman(n: int) -> str` that converts an integer from 1 to 3999 to "
                "its standard upper-case Roman numeral, using the subtractive forms IV, IX, XL, XC, CD and CM.",
         tests=_d("""
             assert int_to_roman(3) == "III"
             assert int_to_roman(4) == "IV"
             assert int_to_roman(58) == "LVIII"
             assert int_to_roman(1994) == "MCMXCIV"
             assert int_to_roman(3999) == "MMMCMXCIX"
             assert int_to_roman(40) == "XL"
         """),
         solution=_d("""
             def int_to_roman(n):
                 table = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
                          (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
                 out = []
                 for value, sym in table:
                     while n >= value:
                         out.append(sym)
                         n -= value
                 return "".join(out)
         """)),
    dict(id="c014", entry="balanced_brackets",
         prompt="Write a Python function `balanced_brackets(s: str) -> bool` that returns True if every bracket "
                "in `s` is correctly matched and nested. The bracket pairs are (), [] and {}; every other "
                "character is ignored. The empty string is balanced.",
         tests=_d("""
             assert balanced_brackets("([]{})") is True
             assert balanced_brackets("([)]") is False
             assert balanced_brackets("") is True
             assert balanced_brackets("a(b)c[d]") is True
             assert balanced_brackets("(((") is False
             assert balanced_brackets("}") is False
         """),
         solution=_d("""
             def balanced_brackets(s):
                 pairs = {")": "(", "]": "[", "}": "{"}
                 stack = []
                 for c in s:
                     if c in "([{":
                         stack.append(c)
                     elif c in pairs:
                         if not stack or stack.pop() != pairs[c]:
                             return False
                 return not stack
         """)),
    dict(id="c015", entry="two_sum",
         prompt="Write a Python function `two_sum(nums: list[int], target: int) -> tuple[int, int] | None` that "
                "returns the indices (i, j) with i < j of two different elements whose sum is `target`. If "
                "several pairs exist, return the one with the smallest j, and among those the smallest i. "
                "Return None if there is no such pair.",
         tests=_d("""
             assert two_sum([2, 7, 11, 15], 9) == (0, 1)
             assert two_sum([3, 2, 4], 6) == (1, 2)
             assert two_sum([3, 3], 6) == (0, 1)
             assert two_sum([1, 2, 3], 7) is None
             assert two_sum([1, 5, 1, 5], 6) == (0, 1)
             assert two_sum([], 0) is None
         """),
         solution=_d("""
             def two_sum(nums, target):
                 seen = {}
                 for j, x in enumerate(nums):
                     if target - x in seen:
                         return (seen[target - x], j)
                     if x not in seen:
                         seen[x] = j
                 return None
         """)),
    dict(id="c016", entry="run_length_encode",
         prompt="Write a Python function `run_length_encode(s: str) -> str` that replaces each run of a repeated "
                "character with the run length followed by the character, for every run including runs of "
                "length 1. For example 'aaabcc' becomes '3a1b2c'. The empty string gives ''.",
         tests=_d("""
             assert run_length_encode("aaabcc") == "3a1b2c"
             assert run_length_encode("") == ""
             assert run_length_encode("a") == "1a"
             assert run_length_encode("aaaaaaaaaaaa") == "12a"
             assert run_length_encode("abab") == "1a1b1a1b"
         """),
         solution=_d("""
             def run_length_encode(s):
                 out = []
                 i = 0
                 while i < len(s):
                     j = i
                     while j < len(s) and s[j] == s[i]:
                         j += 1
                     out.append(f"{j - i}{s[i]}")
                     i = j
                 return "".join(out)
         """)),
    dict(id="c017", entry="run_length_decode",
         prompt="Write a Python function `run_length_decode(s: str) -> str` that reverses run-length encoding "
                "where each run is written as a decimal count (one or more digits) followed by a single "
                "non-digit character, e.g. '3a1b12c' becomes 'aaab' followed by twelve 'c'. The empty string "
                "gives ''.",
         tests=_d("""
             assert run_length_decode("3a1b2c") == "aaabcc"
             assert run_length_decode("") == ""
             assert run_length_decode("12x") == "x" * 12
             assert run_length_decode("1a1 1b") == "a b"
         """),
         solution=_d("""
             import re

             def run_length_decode(s):
                 return "".join(ch * int(n) for n, ch in re.findall(r"(\\d+)(\\D)", s))
         """)),
    dict(id="c018", entry="caesar_shift",
         prompt="Write a Python function `caesar_shift(s: str, k: int) -> str` that shifts every ASCII letter of "
                "`s` forward by `k` places in the alphabet, wrapping from z to a, keeping its case. `k` may be "
                "negative or larger than 26. Every other character is unchanged.",
         tests=_d("""
             assert caesar_shift("abc", 1) == "bcd"
             assert caesar_shift("xyz", 3) == "abc"
             assert caesar_shift("Hello, World!", 13) == "Uryyb, Jbeyq!"
             assert caesar_shift("abc", -1) == "zab"
             assert caesar_shift("Abc", 52) == "Abc"
         """),
         solution=_d("""
             def caesar_shift(s, k):
                 out = []
                 for c in s:
                     if "a" <= c <= "z":
                         out.append(chr((ord(c) - 97 + k) % 26 + 97))
                     elif "A" <= c <= "Z":
                         out.append(chr((ord(c) - 65 + k) % 26 + 65))
                     else:
                         out.append(c)
                 return "".join(out)
         """)),
    dict(id="c019", entry="anagram_groups",
         prompt="Write a Python function `anagram_groups(words: list[str]) -> list[list[str]]` that groups words "
                "that are anagrams of each other (same letters, case-sensitive). Inside each group keep the "
                "words in their input order; order the groups by the input position of their first word.",
         tests=_d("""
             assert anagram_groups(["eat", "tea", "tan", "ate", "nat", "bat"]) == [["eat", "tea", "ate"], ["tan", "nat"], ["bat"]]
             assert anagram_groups([]) == []
             assert anagram_groups(["a"]) == [["a"]]
             assert anagram_groups(["ab", "Ba", "ba"]) == [["ab", "ba"], ["Ba"]]
         """),
         solution=_d("""
             def anagram_groups(words):
                 groups = {}
                 for w in words:
                     groups.setdefault("".join(sorted(w)), []).append(w)
                 return list(groups.values())
         """)),
    dict(id="c020", entry="longest_common_prefix",
         prompt="Write a Python function `longest_common_prefix(words: list[str]) -> str` that returns the "
                "longest string that is a prefix of every word in `words`. Return '' for an empty list.",
         tests=_d("""
             assert longest_common_prefix(["flower", "flow", "flight"]) == "fl"
             assert longest_common_prefix(["dog", "racecar"]) == ""
             assert longest_common_prefix([]) == ""
             assert longest_common_prefix(["same"]) == "same"
             assert longest_common_prefix(["ab", "abc", "abd"]) == "ab"
         """),
         solution=_d("""
             def longest_common_prefix(words):
                 if not words:
                     return ""
                 lo, hi = min(words), max(words)
                 i = 0
                 while i < len(lo) and lo[i] == hi[i]:
                     i += 1
                 return lo[:i]
         """)),
    dict(id="c021", entry="binary_search",
         prompt="Write a Python function `binary_search(xs: list[int], target: int) -> int` that returns the "
                "index of the first occurrence of `target` in the sorted (non-decreasing) list `xs`, or -1 if "
                "it is absent.",
         tests=_d("""
             assert binary_search([1, 3, 5, 7], 5) == 2
             assert binary_search([1, 3, 5, 7], 4) == -1
             assert binary_search([], 1) == -1
             assert binary_search([2, 2, 2, 3], 2) == 0
             assert binary_search([1, 2, 4, 4, 4, 9], 4) == 2
             assert binary_search(list(range(0, 100000, 2)), 99998) == 49999
         """),
         solution=_d("""
             import bisect

             def binary_search(xs, target):
                 i = bisect.bisect_left(xs, target)
                 return i if i < len(xs) and xs[i] == target else -1
         """)),
    dict(id="c022", entry="rotate_matrix",
         prompt="Write a Python function `rotate_matrix(m: list[list[int]]) -> list[list[int]]` that returns a new "
                "matrix equal to `m` rotated 90 degrees clockwise. `m` is rectangular (r rows, c columns, "
                "possibly not square); the result has c rows and r columns. An empty matrix gives [].",
         tests=_d("""
             assert rotate_matrix([[1, 2], [3, 4]]) == [[3, 1], [4, 2]]
             assert rotate_matrix([[1, 2, 3]]) == [[1], [2], [3]]
             assert rotate_matrix([[1], [2], [3]]) == [[3, 2, 1]]
             assert rotate_matrix([]) == []
             assert rotate_matrix([[1, 2, 3], [4, 5, 6]]) == [[4, 1], [5, 2], [6, 3]]
         """),
         solution=_d("""
             def rotate_matrix(m):
                 return [list(row) for row in zip(*m[::-1])]
         """)),
    dict(id="c023", entry="transpose",
         prompt="Write a Python function `transpose(m: list[list[int]]) -> list[list[int]]` that returns the "
                "transpose of the rectangular matrix `m` as a list of lists. An empty matrix gives [].",
         tests=_d("""
             assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]
             assert transpose([]) == []
             assert transpose([[7]]) == [[7]]
             assert transpose([[1], [2]]) == [[1, 2]]
         """),
         solution=_d("""
             def transpose(m):
                 return [list(r) for r in zip(*m)]
         """)),
    dict(id="c024", entry="matmul",
         prompt="Write a Python function `matmul(a: list[list[int]], b: list[list[int]]) -> list[list[int]]` that "
                "returns the matrix product a times b. If the number of columns of `a` differs from the number "
                "of rows of `b`, raise ValueError. Both matrices are non-empty and rectangular.",
         tests=_d("""
             assert matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]) == [[19, 22], [43, 50]]
             assert matmul([[1, 2, 3]], [[1], [2], [3]]) == [[14]]
             assert matmul([[2]], [[3, 4]]) == [[6, 8]]
             try:
                 matmul([[1, 2]], [[1, 2]])
                 raise AssertionError("expected ValueError")
             except ValueError:
                 pass
         """),
         solution=_d("""
             def matmul(a, b):
                 if len(a[0]) != len(b):
                     raise ValueError("shape mismatch")
                 return [[sum(x * y for x, y in zip(row, col)) for col in zip(*b)] for row in a]
         """)),
    dict(id="c025", entry="spiral_order",
         prompt="Write a Python function `spiral_order(m: list[list[int]]) -> list[int]` that returns the "
                "elements of the rectangular matrix `m` in clockwise spiral order, starting at the top-left "
                "corner and moving right first. An empty matrix gives [].",
         tests=_d("""
             assert spiral_order([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]
             assert spiral_order([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]) == [1, 2, 3, 4, 8, 12, 11, 10, 9, 5, 6, 7]
             assert spiral_order([]) == []
             assert spiral_order([[1], [2], [3]]) == [1, 2, 3]
             assert spiral_order([[1, 2]]) == [1, 2]
         """),
         solution=_d("""
             def spiral_order(m):
                 out = []
                 m = [list(r) for r in m]
                 while m:
                     out.extend(m.pop(0))
                     m = [list(r) for r in zip(*m)][::-1]
                 return out
         """)),
    dict(id="c026", entry="fibonacci",
         prompt="Write a Python function `fibonacci(n: int) -> int` that returns the n-th Fibonacci number with "
                "fibonacci(0) == 0 and fibonacci(1) == 1. It must return fibonacci(300) instantly (no naive "
                "recursion). Raise ValueError for negative n.",
         tests=_d("""
             assert fibonacci(0) == 0
             assert fibonacci(1) == 1
             assert fibonacci(10) == 55
             assert fibonacci(300) == 222232244629420445529739893461909967206666939096499764990979600
             try:
                 fibonacci(-1)
                 raise AssertionError("expected ValueError")
             except ValueError:
                 pass
         """),
         solution=_d("""
             def fibonacci(n):
                 if n < 0:
                     raise ValueError("negative")
                 a, b = 0, 1
                 for _ in range(n):
                     a, b = b, a + b
                 return a
         """)),
    dict(id="c027", entry="climb_stairs",
         prompt="Write a Python function `climb_stairs(n: int) -> int` that returns the number of distinct ways "
                "to climb a staircase of `n` steps taking 1 or 2 steps at a time. climb_stairs(0) is 1 (the "
                "empty way). n is at most 90.",
         tests=_d("""
             assert climb_stairs(0) == 1
             assert climb_stairs(1) == 1
             assert climb_stairs(2) == 2
             assert climb_stairs(5) == 8
             assert climb_stairs(90) == 4660046610375530309
         """),
         solution=_d("""
             def climb_stairs(n):
                 a, b = 1, 1
                 for _ in range(n):
                     a, b = b, a + b
                 return a
         """)),
    dict(id="c028", entry="coin_change",
         prompt="Write a Python function `coin_change(coins: list[int], amount: int) -> int` that returns the "
                "minimum number of coins (each denomination usable any number of times) that sum exactly to "
                "`amount`, or -1 if it cannot be done. coin_change(coins, 0) is 0. All coins are positive.",
         tests=_d("""
             assert coin_change([1, 2, 5], 11) == 3
             assert coin_change([2], 3) == -1
             assert coin_change([1], 0) == 0
             assert coin_change([186, 419, 83, 408], 6249) == 20
             assert coin_change([3, 7], 5) == -1
         """),
         solution=_d("""
             def coin_change(coins, amount):
                 INF = float("inf")
                 best = [0] + [INF] * amount
                 for a in range(1, amount + 1):
                     for c in coins:
                         if c <= a and best[a - c] + 1 < best[a]:
                             best[a] = best[a - c] + 1
                 return -1 if best[amount] == INF else best[amount]
         """)),
    dict(id="c029", entry="longest_increasing_subsequence",
         prompt="Write a Python function `longest_increasing_subsequence(xs: list[int]) -> int` that returns the "
                "length of the longest strictly increasing subsequence of `xs` (elements need not be "
                "contiguous). An empty list gives 0.",
         tests=_d("""
             assert longest_increasing_subsequence([10, 9, 2, 5, 3, 7, 101, 18]) == 4
             assert longest_increasing_subsequence([]) == 0
             assert longest_increasing_subsequence([7, 7, 7]) == 1
             assert longest_increasing_subsequence([0, 1, 0, 3, 2, 3]) == 4
             assert longest_increasing_subsequence(list(range(2000))) == 2000
         """),
         solution=_d("""
             import bisect

             def longest_increasing_subsequence(xs):
                 tails = []
                 for x in xs:
                     i = bisect.bisect_left(tails, x)
                     if i == len(tails):
                         tails.append(x)
                     else:
                         tails[i] = x
                 return len(tails)
         """)),
    dict(id="c030", entry="edit_distance",
         prompt="Write a Python function `edit_distance(a: str, b: str) -> int` that returns the Levenshtein "
                "distance between `a` and `b`: the minimum number of single-character insertions, deletions "
                "and substitutions that turn `a` into `b`.",
         tests=_d("""
             assert edit_distance("kitten", "sitting") == 3
             assert edit_distance("", "abc") == 3
             assert edit_distance("abc", "abc") == 0
             assert edit_distance("flaw", "lawn") == 2
             assert edit_distance("intention", "execution") == 5
         """),
         solution=_d("""
             def edit_distance(a, b):
                 prev = list(range(len(b) + 1))
                 for i, ca in enumerate(a, 1):
                     cur = [i]
                     for j, cb in enumerate(b, 1):
                         cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
                     prev = cur
                 return prev[-1]
         """)),
]

TASKS += [
    dict(id="c031", entry="knapsack",
         prompt="Write a Python function `knapsack(items: list[tuple[int, int]], capacity: int) -> int` for the "
                "0/1 knapsack problem: each item is (weight, value) and may be taken at most once. Return the "
                "largest total value whose total weight is at most `capacity`. Weights and values are "
                "non-negative integers.",
         tests=_d("""
             assert knapsack([(1, 1), (3, 4), (4, 5), (5, 7)], 7) == 9
             assert knapsack([], 10) == 0
             assert knapsack([(5, 10)], 4) == 0
             assert knapsack([(2, 3), (2, 3), (2, 3)], 4) == 6
             assert knapsack([(10, 60), (20, 100), (30, 120)], 50) == 220
         """),
         solution=_d("""
             def knapsack(items, capacity):
                 best = [0] * (capacity + 1)
                 for w, v in items:
                     for c in range(capacity, w - 1, -1):
                         best[c] = max(best[c], best[c - w] + v)
                 return best[capacity]
         """)),
    dict(id="c032", entry="max_subarray_sum",
         prompt="Write a Python function `max_subarray_sum(xs: list[int]) -> int` that returns the largest sum of "
                "a non-empty contiguous sub-list of `xs`. If every number is negative, the answer is the "
                "largest single number. Raise ValueError for an empty list.",
         tests=_d("""
             assert max_subarray_sum([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6
             assert max_subarray_sum([-3, -1, -2]) == -1
             assert max_subarray_sum([5]) == 5
             assert max_subarray_sum([1, 2, 3]) == 6
             try:
                 max_subarray_sum([])
                 raise AssertionError("expected ValueError")
             except ValueError:
                 pass
         """),
         solution=_d("""
             def max_subarray_sum(xs):
                 if not xs:
                     raise ValueError("empty")
                 best = cur = xs[0]
                 for x in xs[1:]:
                     cur = max(x, cur + x)
                     best = max(best, cur)
                 return best
         """)),
    dict(id="c033", entry="count_islands",
         prompt="Write a Python function `count_islands(grid: list[str]) -> int` where `grid` is a list of equal-"
                "length strings of '1' (land) and '0' (water). Return the number of islands: groups of land "
                "cells connected horizontally or vertically (not diagonally). An empty grid has 0 islands.",
         tests=_d("""
             assert count_islands(["11000", "11000", "00100", "00011"]) == 3
             assert count_islands([]) == 0
             assert count_islands(["000"]) == 0
             assert count_islands(["101", "010", "101"]) == 5
             assert count_islands(["111", "101", "111"]) == 1
         """),
         solution=_d("""
             def count_islands(grid):
                 rows = len(grid)
                 cols = len(grid[0]) if rows else 0
                 seen = set()
                 count = 0
                 for r in range(rows):
                     for c in range(cols):
                         if grid[r][c] == "1" and (r, c) not in seen:
                             count += 1
                             stack = [(r, c)]
                             seen.add((r, c))
                             while stack:
                                 y, x = stack.pop()
                                 for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                                     if 0 <= ny < rows and 0 <= nx < cols and grid[ny][nx] == "1" and (ny, nx) not in seen:
                                         seen.add((ny, nx))
                                         stack.append((ny, nx))
                 return count
         """)),
    dict(id="c034", entry="shortest_path_length",
         prompt="Write a Python function `shortest_path_length(graph: dict[str, list[str]], start: str, goal: "
                "str) -> int` that returns the number of edges on a shortest path from `start` to `goal` in the "
                "directed, unweighted graph given as an adjacency dictionary (nodes that appear only as "
                "neighbours may be missing as keys). Return 0 if start == goal and -1 if goal is unreachable.",
         tests=_d("""
             g = {"a": ["b", "c"], "b": ["d"], "c": ["d"], "d": ["e"]}
             assert shortest_path_length(g, "a", "e") == 3
             assert shortest_path_length(g, "a", "a") == 0
             assert shortest_path_length(g, "e", "a") == -1
             assert shortest_path_length({"x": ["y"], "y": ["x"]}, "x", "y") == 1
             assert shortest_path_length({}, "p", "q") == -1
         """),
         solution=_d("""
             from collections import deque

             def shortest_path_length(graph, start, goal):
                 if start == goal:
                     return 0
                 seen = {start}
                 q = deque([(start, 0)])
                 while q:
                     node, d = q.popleft()
                     for nxt in graph.get(node, []):
                         if nxt == goal:
                             return d + 1
                         if nxt not in seen:
                             seen.add(nxt)
                             q.append((nxt, d + 1))
                 return -1
         """)),
    dict(id="c035", entry="topological_sort",
         prompt="Write a Python function `topological_sort(n: int, edges: list[tuple[int, int]]) -> list[int] | "
                "None` for a directed graph with nodes 0..n-1, where (u, v) means u must come before v. Return "
                "a topological order; when several nodes are available at once, always take the smallest "
                "number first (so the answer is unique). Return None if the graph has a cycle.",
         tests=_d("""
             assert topological_sort(4, [(0, 1), (0, 2), (1, 3), (2, 3)]) == [0, 1, 2, 3]
             assert topological_sort(3, [(2, 0), (2, 1)]) == [2, 0, 1]
             assert topological_sort(3, [(0, 1), (1, 2), (2, 0)]) is None
             assert topological_sort(0, []) == []
             assert topological_sort(3, []) == [0, 1, 2]
         """),
         solution=_d("""
             import heapq

             def topological_sort(n, edges):
                 indeg = [0] * n
                 adj = [[] for _ in range(n)]
                 for u, v in edges:
                     adj[u].append(v)
                     indeg[v] += 1
                 heap = [i for i in range(n) if indeg[i] == 0]
                 heapq.heapify(heap)
                 out = []
                 while heap:
                     u = heapq.heappop(heap)
                     out.append(u)
                     for v in adj[u]:
                         indeg[v] -= 1
                         if indeg[v] == 0:
                             heapq.heappush(heap, v)
                 return out if len(out) == n else None
         """)),
    dict(id="c036", entry="has_cycle_undirected",
         prompt="Write a Python function `has_cycle_undirected(n: int, edges: list[tuple[int, int]]) -> bool` "
                "that returns True if the undirected graph with nodes 0..n-1 and the given edges contains a "
                "cycle. There are no self-loops and no repeated edges.",
         tests=_d("""
             assert has_cycle_undirected(3, [(0, 1), (1, 2), (2, 0)]) is True
             assert has_cycle_undirected(4, [(0, 1), (1, 2), (2, 3)]) is False
             assert has_cycle_undirected(1, []) is False
             assert has_cycle_undirected(5, [(0, 1), (2, 3), (3, 4), (4, 2)]) is True
         """),
         solution=_d("""
             def has_cycle_undirected(n, edges):
                 parent = list(range(n))

                 def find(x):
                     while parent[x] != x:
                         parent[x] = parent[parent[x]]
                         x = parent[x]
                     return x

                 for u, v in edges:
                     ru, rv = find(u), find(v)
                     if ru == rv:
                         return True
                     parent[ru] = rv
                 return False
         """)),
    dict(id="c037", entry="dijkstra",
         prompt="Write a Python function `dijkstra(graph: dict[str, list[tuple[str, int]]], start: str) -> "
                "dict[str, int]` that returns the shortest distance from `start` to every node reachable from "
                "it (including start itself at distance 0). `graph` maps a node to a list of (neighbour, "
                "non-negative weight) pairs for directed edges; nodes appearing only as neighbours may be "
                "missing as keys. Unreachable nodes are left out of the result.",
         tests=_d("""
             g = {"a": [("b", 1), ("c", 4)], "b": [("c", 2), ("d", 5)], "c": [("d", 1)], "e": [("a", 1)]}
             assert dijkstra(g, "a") == {"a": 0, "b": 1, "c": 3, "d": 4}
             assert dijkstra(g, "d") == {"d": 0}
             assert dijkstra({"x": [("y", 0)]}, "x") == {"x": 0, "y": 0}
         """),
         solution=_d("""
             import heapq

             def dijkstra(graph, start):
                 dist = {start: 0}
                 heap = [(0, start)]
                 while heap:
                     d, u = heapq.heappop(heap)
                     if d > dist[u]:
                         continue
                     for v, w in graph.get(u, []):
                         if v not in dist or d + w < dist[v]:
                             dist[v] = d + w
                             heapq.heappush(heap, (d + w, v))
                 return dist
         """)),
    dict(id="c038", entry="parse_query_string",
         prompt="Write a Python function `parse_query_string(qs: str) -> dict[str, list[str]]` that parses a URL "
                "query string such as 'a=1&b=2&a=3' into a dictionary mapping each key to the list of its values "
                "in order of appearance. Percent-escapes and '+' (meaning a space) are decoded in keys and "
                "values. A pair without '=' has value ''. Empty pairs (from '&&' or a leading/trailing '&') are "
                "ignored. The empty string gives {}.",
         tests=_d("""
             assert parse_query_string("a=1&b=2&a=3") == {"a": ["1", "3"], "b": ["2"]}
             assert parse_query_string("") == {}
             assert parse_query_string("name=J%C3%B6rg+Smith") == {"name": ["J\\u00f6rg Smith"]}
             assert parse_query_string("flag&x=") == {"flag": [""], "x": [""]}
             assert parse_query_string("&a=1&&") == {"a": ["1"]}
         """),
         solution=_d("""
             from urllib.parse import unquote_plus

             def parse_query_string(qs):
                 out = {}
                 for pair in qs.split("&"):
                     if not pair:
                         continue
                     key, _, value = pair.partition("=")
                     out.setdefault(unquote_plus(key), []).append(unquote_plus(value))
                 return out
         """)),
    dict(id="c039", entry="parse_duration",
         prompt="Write a Python function `parse_duration(s: str) -> int` that converts a duration string made of "
                "one or more parts like '1h', '30m', '45s' (in any order, each unit at most once, no spaces) "
                "into a total number of seconds, e.g. '1h30m' -> 5400. Units: h (hours), m (minutes), s "
                "(seconds). Raise ValueError for an empty string or any text that does not match this format.",
         tests=_d("""
             assert parse_duration("1h30m") == 5400
             assert parse_duration("45s") == 45
             assert parse_duration("2h5s") == 7205
             assert parse_duration("10m1h") == 4200
             for bad in ["", "5", "1x", "1h1h", "h", "1h 2m"]:
                 try:
                     parse_duration(bad)
                     raise AssertionError("expected ValueError for " + repr(bad))
                 except ValueError:
                     pass
         """),
         solution=_d("""
             import re

             def parse_duration(s):
                 if not s or not re.fullmatch(r"(?:\\d+[hms])+", s):
                     raise ValueError(s)
                 parts = re.findall(r"(\\d+)([hms])", s)
                 units = [u for _, u in parts]
                 if len(set(units)) != len(units):
                     raise ValueError(s)
                 mult = {"h": 3600, "m": 60, "s": 1}
                 return sum(int(n) * mult[u] for n, u in parts)
         """)),
    dict(id="c040", entry="days_between",
         prompt="Write a Python function `days_between(a: str, b: str) -> int` that takes two dates in ISO format "
                "'YYYY-MM-DD' and returns the number of days from a to b (negative if b is earlier). Use the "
                "datetime module.",
         tests=_d("""
             assert days_between("2024-01-01", "2024-01-31") == 30
             assert days_between("2024-03-01", "2024-02-28") == -2
             assert days_between("2023-01-01", "2024-01-01") == 365
             assert days_between("2024-01-01", "2025-01-01") == 366
             assert days_between("2026-12-19", "2026-12-19") == 0
         """),
         solution=_d("""
             from datetime import date

             def days_between(a, b):
                 return (date.fromisoformat(b) - date.fromisoformat(a)).days
         """)),
    dict(id="c041", entry="weekday_name",
         prompt="Write a Python function `weekday_name(iso_date: str) -> str` that returns the English weekday "
                "name ('Monday' ... 'Sunday') of a date given as 'YYYY-MM-DD'. Do not depend on the system "
                "locale.",
         tests=_d("""
             assert weekday_name("2024-01-01") == "Monday"
             assert weekday_name("2000-02-29") == "Tuesday"
             assert weekday_name("2026-12-19") == "Saturday"
             assert weekday_name("1970-01-01") == "Thursday"
         """),
         solution=_d("""
             from datetime import date

             def weekday_name(iso_date):
                 names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
                 return names[date.fromisoformat(iso_date).weekday()]
         """)),
    dict(id="c042", entry="is_leap_year",
         prompt="Write a Python function `is_leap_year(year: int) -> bool` using the Gregorian rule: a year is a "
                "leap year if it is divisible by 4, except years divisible by 100, which are leap years only if "
                "also divisible by 400.",
         tests=_d("""
             assert is_leap_year(2024) is True
             assert is_leap_year(1900) is False
             assert is_leap_year(2000) is True
             assert is_leap_year(2023) is False
             assert is_leap_year(2400) is True
         """),
         solution=_d("""
             def is_leap_year(year):
                 return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
         """)),
    dict(id="c043", entry="add_business_days",
         prompt="Write a Python function `add_business_days(iso_date: str, n: int) -> str` that returns the date "
                "(as 'YYYY-MM-DD') that is `n` business days after the given date, where business days are "
                "Monday to Friday (no holidays). n >= 0. Counting starts from the day after the given date; "
                "n == 0 returns the given date unchanged even if it is a weekend.",
         tests=_d("""
             assert add_business_days("2024-01-05", 1) == "2024-01-08"
             assert add_business_days("2024-01-01", 5) == "2024-01-08"
             assert add_business_days("2024-01-06", 0) == "2024-01-06"
             assert add_business_days("2024-01-06", 1) == "2024-01-08"
             assert add_business_days("2024-12-30", 3) == "2025-01-02"
         """),
         solution=_d("""
             from datetime import date, timedelta

             def add_business_days(iso_date, n):
                 d = date.fromisoformat(iso_date)
                 while n > 0:
                     d += timedelta(days=1)
                     if d.weekday() < 5:
                         n -= 1
                 return d.isoformat()
         """)),
    dict(id="c044", entry="extract_emails",
         prompt="Write a Python function `extract_emails(text: str) -> list[str]` that returns every e-mail "
                "address in `text`, in order of appearance, without duplicates (keep the first occurrence). An "
                "address is: one or more of letters, digits, '.', '_', '%', '+', '-'; then '@'; then one or "
                "more labels of letters, digits or '-' separated by single dots, with a final label of at "
                "least two letters. Matching is case-sensitive for duplicates.",
         tests=_d("""
             assert extract_emails("Write to ann@example.com or bob.smith+x@mail.co.uk.") == ["ann@example.com", "bob.smith+x@mail.co.uk"]
             assert extract_emails("none here") == []
             assert extract_emails("a@b.cd a@b.cd c@d.ef") == ["a@b.cd", "c@d.ef"]
             assert extract_emails("bad@host x@y.z ok@sub-domain.org") == ["ok@sub-domain.org"]
         """),
         solution=_d("""
             import re

             def extract_emails(text):
                 found = re.findall(r"[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\\.)+[A-Za-z]{2,}", text)
                 out = []
                 for e in found:
                     if e not in out:
                         out.append(e)
                 return out
         """)),
    dict(id="c045", entry="is_valid_ipv4",
         prompt="Write a Python function `is_valid_ipv4(s: str) -> bool` that returns True if `s` is a dotted-"
                "decimal IPv4 address: exactly four parts separated by '.', each part one to three ASCII digits "
                "with a value from 0 to 255 and no leading zero unless the part is exactly '0'. No spaces or "
                "other characters are allowed.",
         tests=_d("""
             assert is_valid_ipv4("198.51.100.23") is True
             assert is_valid_ipv4("255.255.255.255") is True
             assert is_valid_ipv4("0.0.0.0") is True
             assert is_valid_ipv4("256.1.1.1") is False
             assert is_valid_ipv4("01.1.1.1") is False
             assert is_valid_ipv4("1.1.1") is False
             assert is_valid_ipv4("1.1.1.1.") is False
             assert is_valid_ipv4(" 1.1.1.1") is False
         """),
         solution=_d("""
             def is_valid_ipv4(s):
                 parts = s.split(".")
                 if len(parts) != 4:
                     return False
                 for p in parts:
                     if not (1 <= len(p) <= 3) or not all(c in "0123456789" for c in p):
                         return False
                     if len(p) > 1 and p[0] == "0":
                         return False
                     if int(p) > 255:
                         return False
                 return True
         """)),
    dict(id="c046", entry="camel_to_snake",
         prompt="Write a Python function `camel_to_snake(name: str) -> str` that converts a camelCase or "
                "PascalCase identifier made of ASCII letters and digits to snake_case: insert '_' before each "
                "upper-case letter that is not at the start, then lower-case everything. Digits stay attached "
                "to the preceding text. Example: 'parseHttpRequest2' -> 'parse_http_request2'.",
         tests=_d("""
             assert camel_to_snake("parseHttpRequest2") == "parse_http_request2"
             assert camel_to_snake("CamelCase") == "camel_case"
             assert camel_to_snake("already") == "already"
             assert camel_to_snake("aBC") == "a_b_c"
             assert camel_to_snake("") == ""
         """),
         solution=_d("""
             def camel_to_snake(name):
                 out = []
                 for i, c in enumerate(name):
                     if c.isupper() and i > 0:
                         out.append("_")
                     out.append(c.lower())
                 return "".join(out)
         """)),
    dict(id="c047", entry="snake_to_camel",
         prompt="Write a Python function `snake_to_camel(name: str) -> str` that converts a snake_case identifier "
                "(lower-case words joined by single underscores) to lowerCamelCase: the first word stays lower-"
                "case and every following word is capitalised. Example: 'max_retry_count' -> 'maxRetryCount'.",
         tests=_d("""
             assert snake_to_camel("max_retry_count") == "maxRetryCount"
             assert snake_to_camel("single") == "single"
             assert snake_to_camel("a_b_c") == "aBC"
             assert snake_to_camel("http_2_client") == "http2Client"
         """),
         solution=_d("""
             def snake_to_camel(name):
                 first, *rest = name.split("_")
                 return first + "".join(w[:1].upper() + w[1:] for w in rest)
         """)),
    dict(id="c048", entry="word_wrap",
         prompt="Write a Python function `word_wrap(text: str, width: int) -> list[str]` that greedily wraps the "
                "words of `text` (split on whitespace) into lines of at most `width` characters, joining words "
                "on a line with single spaces. A word longer than `width` goes on a line of its own, unbroken. "
                "Empty or all-whitespace text gives [].",
         tests=_d("""
             assert word_wrap("the quick brown fox jumps", 10) == ["the quick", "brown fox", "jumps"]
             assert word_wrap("", 5) == []
             assert word_wrap("a extraordinarily b", 5) == ["a", "extraordinarily", "b"]
             assert word_wrap("one two", 7) == ["one two"]
             assert word_wrap("  spaced   out  ", 3) == ["spaced", "out"]
         """),
         solution=_d("""
             def word_wrap(text, width):
                 lines, cur = [], ""
                 for w in text.split():
                     if not cur:
                         cur = w
                     elif len(cur) + 1 + len(w) <= width:
                         cur += " " + w
                     else:
                         lines.append(cur)
                         cur = w
                 if cur:
                     lines.append(cur)
                 return lines
         """)),
    dict(id="c049", entry="count_vowels",
         prompt="Write a Python function `count_vowels(s: str) -> int` that counts the vowels a, e, i, o, u in "
                "`s`, case-insensitively. 'y' is not a vowel; accented letters are not counted.",
         tests=_d("""
             assert count_vowels("Hello World") == 3
             assert count_vowels("") == 0
             assert count_vowels("AEIOUaeiou") == 10
             assert count_vowels("rhythm") == 0
             assert count_vowels("caf\\u00e9") == 1
         """),
         solution=_d("""
             def count_vowels(s):
                 return sum(1 for c in s.lower() if c in "aeiou")
         """)),
    dict(id="c050", entry="title_case",
         prompt="Write a Python function `title_case(s: str, minor: set[str]) -> str` that capitalises the first "
                "letter of every space-separated word and lower-cases the rest, except words whose lower-case "
                "form is in `minor`, which are written fully in lower case unless they are the first word. "
                "Single spaces separate words in input and output.",
         tests=_d("""
             assert title_case("the lord of the rings", {"of", "the"}) == "The Lord of the Rings"
             assert title_case("A TALE OF TWO CITIES", {"of"}) == "A Tale of Two Cities"
             assert title_case("of mice and men", {"of", "and"}) == "Of Mice and Men"
             assert title_case("hello", set()) == "Hello"
         """),
         solution=_d("""
             def title_case(s, minor):
                 out = []
                 for i, w in enumerate(s.split(" ")):
                     low = w.lower()
                     if i > 0 and low in minor:
                         out.append(low)
                     else:
                         out.append(low[:1].upper() + low[1:])
                 return " ".join(out)
         """)),
    dict(id="c051", entry="count_set_bits",
         prompt="Write a Python function `count_set_bits(n: int) -> int` that returns the number of 1 bits in the "
                "binary representation of the non-negative integer `n`.",
         tests=_d("""
             assert count_set_bits(0) == 0
             assert count_set_bits(7) == 3
             assert count_set_bits(8) == 1
             assert count_set_bits(255) == 8
             assert count_set_bits(2 ** 100 + 1) == 2
         """),
         solution=_d("""
             def count_set_bits(n):
                 return bin(n).count("1")
         """)),
    dict(id="c052", entry="is_power_of_two",
         prompt="Write a Python function `is_power_of_two(n: int) -> bool` that returns True if `n` is a positive "
                "integer power of two (1, 2, 4, 8, ...). Zero and negative numbers return False.",
         tests=_d("""
             assert is_power_of_two(1) is True
             assert is_power_of_two(2) is True
             assert is_power_of_two(1024) is True
             assert is_power_of_two(0) is False
             assert is_power_of_two(-4) is False
             assert is_power_of_two(6) is False
         """),
         solution=_d("""
             def is_power_of_two(n):
                 return n > 0 and n & (n - 1) == 0
         """)),
    dict(id="c053", entry="reverse_bits_32",
         prompt="Write a Python function `reverse_bits_32(n: int) -> int` that treats `n` (0 <= n < 2**32) as a "
                "32-bit unsigned integer and returns the integer whose 32 bits are in reverse order.",
         tests=_d("""
             assert reverse_bits_32(0) == 0
             assert reverse_bits_32(1) == 2 ** 31
             assert reverse_bits_32(43261596) == 964176192
             assert reverse_bits_32(2 ** 32 - 1) == 2 ** 32 - 1
             assert reverse_bits_32(2 ** 31) == 1
         """),
         solution=_d("""
             def reverse_bits_32(n):
                 return int(format(n, "032b")[::-1], 2)
         """)),
    dict(id="c054", entry="gray_code",
         prompt="Write a Python function `gray_code(n: int) -> list[int]` that returns the standard reflected "
                "binary Gray code sequence of length 2**n, where element i is i ^ (i >> 1). gray_code(0) is [0].",
         tests=_d("""
             assert gray_code(0) == [0]
             assert gray_code(1) == [0, 1]
             assert gray_code(2) == [0, 1, 3, 2]
             assert gray_code(3) == [0, 1, 3, 2, 6, 7, 5, 4]
             assert len(gray_code(10)) == 1024
         """),
         solution=_d("""
             def gray_code(n):
                 return [i ^ (i >> 1) for i in range(2 ** n)]
         """)),
    dict(id="c055", entry="single_number",
         prompt="Write a Python function `single_number(xs: list[int]) -> int` where every integer in the non-"
                "empty list `xs` appears exactly twice except one, which appears once. Return that one.",
         tests=_d("""
             assert single_number([2, 2, 1]) == 1
             assert single_number([4, 1, 2, 1, 2]) == 4
             assert single_number([7]) == 7
             assert single_number([-3, 5, 5]) == -3
         """),
         solution=_d("""
             def single_number(xs):
                 out = 0
                 for x in xs:
                     out ^= x
                 return out
         """)),
    dict(id="c056", entry="to_base",
         prompt="Write a Python function `to_base(n: int, base: int) -> str` that writes the integer `n` in the "
                "given base (2 to 36) using digits 0-9 then lower-case a-z. Negative numbers get a leading "
                "'-'. Zero is '0'. Raise ValueError if base is outside 2..36.",
         tests=_d("""
             assert to_base(255, 16) == "ff"
             assert to_base(0, 2) == "0"
             assert to_base(-10, 2) == "-1010"
             assert to_base(35, 36) == "z"
             assert to_base(36, 36) == "10"
             try:
                 to_base(5, 1)
                 raise AssertionError("expected ValueError")
             except ValueError:
                 pass
         """),
         solution=_d("""
             def to_base(n, base):
                 if not 2 <= base <= 36:
                     raise ValueError("base")
                 digits = "0123456789abcdefghijklmnopqrstuvwxyz"
                 if n == 0:
                     return "0"
                 sign = "-" if n < 0 else ""
                 n = abs(n)
                 out = []
                 while n:
                     n, r = divmod(n, base)
                     out.append(digits[r])
                 return sign + "".join(reversed(out))
         """)),
    dict(id="c057", entry="digital_root",
         prompt="Write a Python function `digital_root(n: int) -> int` that repeatedly sums the decimal digits of "
                "the non-negative integer `n` until a single digit remains, and returns it. digital_root(0) is "
                "0.",
         tests=_d("""
             assert digital_root(0) == 0
             assert digital_root(16) == 7
             assert digital_root(942) == 6
             assert digital_root(493193) == 2
             assert digital_root(9) == 9
         """),
         solution=_d("""
             def digital_root(n):
                 while n >= 10:
                     n = sum(int(c) for c in str(n))
                 return n
         """)),
    dict(id="c058", entry="prime_factors",
         prompt="Write a Python function `prime_factors(n: int) -> list[int]` that returns the prime factors of "
                "the integer n >= 2 in non-decreasing order, with repetition (so their product is n). "
                "prime_factors(1) is [].",
         tests=_d("""
             assert prime_factors(12) == [2, 2, 3]
             assert prime_factors(1) == []
             assert prime_factors(97) == [97]
             assert prime_factors(360) == [2, 2, 2, 3, 3, 5]
             assert prime_factors(600851475143) == [71, 839, 1471, 6857]
         """),
         solution=_d("""
             def prime_factors(n):
                 out = []
                 d = 2
                 while d * d <= n:
                     while n % d == 0:
                         out.append(d)
                         n //= d
                     d += 1
                 if n > 1:
                     out.append(n)
                 return out
         """)),
    dict(id="c059", entry="lcm_list",
         prompt="Write a Python function `lcm_list(xs: list[int]) -> int` that returns the least common multiple "
                "of a non-empty list of positive integers.",
         tests=_d("""
             assert lcm_list([4, 6]) == 12
             assert lcm_list([5]) == 5
             assert lcm_list(list(range(1, 11))) == 2520
             assert lcm_list([7, 13, 1]) == 91
         """),
         solution=_d("""
             from math import gcd

             def lcm_list(xs):
                 out = 1
                 for x in xs:
                     out = out * x // gcd(out, x)
                 return out
         """)),
    dict(id="c060", entry="perfect_numbers",
         prompt="Write a Python function `perfect_numbers(limit: int) -> list[int]` that returns, in increasing "
                "order, every perfect number less than or equal to `limit`: a positive integer equal to the sum "
                "of its positive divisors excluding itself. limit is at most 10000.",
         tests=_d("""
             assert perfect_numbers(10) == [6]
             assert perfect_numbers(5) == []
             assert perfect_numbers(10000) == [6, 28, 496, 8128]
             assert perfect_numbers(28) == [6, 28]
         """),
         solution=_d("""
             def perfect_numbers(limit):
                 out = []
                 for n in range(2, limit + 1):
                     s = 1
                     d = 2
                     while d * d <= n:
                         if n % d == 0:
                             s += d
                             if d != n // d:
                                 s += n // d
                         d += 1
                     if s == n:
                         out.append(n)
                 return out
         """)),
]

TASKS += [
    dict(id="c061", entry="Stack",
         prompt="Write a Python class `Stack` with methods `push(x)` (no return value), `pop()` (removes and "
                "returns the top item; raises IndexError if empty), `peek()` (returns the top item without "
                "removing it; raises IndexError if empty), `is_empty()` (returns bool) and `__len__` (number "
                "of items).",
         tests=_d("""
             s = Stack()
             assert s.is_empty() is True and len(s) == 0
             s.push(1); s.push(2)
             assert s.peek() == 2 and len(s) == 2
             assert s.pop() == 2 and s.pop() == 1
             assert s.is_empty() is True
             for method in (s.pop, s.peek):
                 try:
                     method()
                     raise AssertionError("expected IndexError")
                 except IndexError:
                     pass
         """),
         solution=_d("""
             class Stack:
                 def __init__(self):
                     self._items = []

                 def push(self, x):
                     self._items.append(x)

                 def pop(self):
                     if not self._items:
                         raise IndexError("empty")
                     return self._items.pop()

                 def peek(self):
                     if not self._items:
                         raise IndexError("empty")
                     return self._items[-1]

                 def is_empty(self):
                     return not self._items

                 def __len__(self):
                     return len(self._items)
         """)),
    dict(id="c062", entry="LRUCache",
         prompt="Write a Python class `LRUCache` with `__init__(self, capacity: int)` (capacity >= 1), "
                "`get(key)` that returns the stored value or -1 if absent (a successful get marks the key as "
                "most recently used), and `put(key, value)` that inserts or updates the key (marking it most "
                "recently used) and, if the cache then holds more than `capacity` keys, evicts the least "
                "recently used key.",
         tests=_d("""
             c = LRUCache(2)
             c.put(1, 1); c.put(2, 2)
             assert c.get(1) == 1
             c.put(3, 3)
             assert c.get(2) == -1
             c.put(4, 4)
             assert c.get(1) == -1
             assert c.get(3) == 3 and c.get(4) == 4
             d = LRUCache(1)
             d.put("a", 1); d.put("a", 5)
             assert d.get("a") == 5
             d.put("b", 2)
             assert d.get("a") == -1 and d.get("b") == 2
         """),
         solution=_d("""
             from collections import OrderedDict

             class LRUCache:
                 def __init__(self, capacity):
                     self.capacity = capacity
                     self.data = OrderedDict()

                 def get(self, key):
                     if key not in self.data:
                         return -1
                     self.data.move_to_end(key)
                     return self.data[key]

                 def put(self, key, value):
                     self.data[key] = value
                     self.data.move_to_end(key)
                     if len(self.data) > self.capacity:
                         self.data.popitem(last=False)
         """)),
    dict(id="c063", entry="BankAccount",
         prompt="Write a Python class `BankAccount` with `__init__(self, owner: str, balance: int = 0)`, "
                "`deposit(amount)` and `withdraw(amount)` that each return the new balance, and a read-only "
                "attribute or property `balance`. Both methods raise ValueError if amount <= 0; withdraw "
                "raises ValueError if amount exceeds the balance (the balance is then unchanged). Amounts are "
                "integers (pence).",
         tests=_d("""
             a = BankAccount("Ann")
             assert a.balance == 0
             assert a.deposit(500) == 500
             assert a.withdraw(200) == 300
             for bad in (lambda: a.withdraw(1000), lambda: a.deposit(0), lambda: a.withdraw(-5)):
                 try:
                     bad()
                     raise AssertionError("expected ValueError")
                 except ValueError:
                     pass
             assert a.balance == 300
             assert BankAccount("Bo", 50).balance == 50
         """),
         solution=_d("""
             class BankAccount:
                 def __init__(self, owner, balance=0):
                     self.owner = owner
                     self._balance = balance

                 @property
                 def balance(self):
                     return self._balance

                 def deposit(self, amount):
                     if amount <= 0:
                         raise ValueError("amount")
                     self._balance += amount
                     return self._balance

                 def withdraw(self, amount):
                     if amount <= 0 or amount > self._balance:
                         raise ValueError("amount")
                     self._balance -= amount
                     return self._balance
         """)),
    dict(id="c064", entry="Vector2",
         prompt="Write a Python class `Vector2` for 2-D vectors with attributes `x` and `y`, supporting "
                "`v + w`, `v - w`, `v * k` (k a number, scaling), `==` (component-wise equality), `abs(v)` "
                "(Euclidean length as a float) and a method `dot(w)` returning the dot product.",
         tests=_d("""
             v, w = Vector2(1, 2), Vector2(3, 4)
             assert v + w == Vector2(4, 6)
             assert w - v == Vector2(2, 2)
             assert v * 3 == Vector2(3, 6)
             assert abs(abs(w) - 5.0) < 1e-9
             assert v.dot(w) == 11
             assert (v == Vector2(1, 3)) is False
             assert v.x == 1 and v.y == 2
         """),
         solution=_d("""
             import math

             class Vector2:
                 def __init__(self, x, y):
                     self.x = x
                     self.y = y

                 def __add__(self, o):
                     return Vector2(self.x + o.x, self.y + o.y)

                 def __sub__(self, o):
                     return Vector2(self.x - o.x, self.y - o.y)

                 def __mul__(self, k):
                     return Vector2(self.x * k, self.y * k)

                 def __eq__(self, o):
                     return isinstance(o, Vector2) and self.x == o.x and self.y == o.y

                 def __abs__(self):
                     return math.hypot(self.x, self.y)

                 def dot(self, o):
                     return self.x * o.x + self.y * o.y
         """)),
    dict(id="c065", entry="TrafficLight",
         prompt="Write a Python class `TrafficLight` modelling a state machine with states 'red', 'green' and "
                "'amber'. It starts in 'red'. Attribute or property `state` gives the current state. Method "
                "`advance()` moves red -> green -> amber -> red and returns the new state. Method "
                "`emergency()` sets the state to 'red' from any state and returns 'red'.",
         tests=_d("""
             t = TrafficLight()
             assert t.state == "red"
             assert t.advance() == "green"
             assert t.advance() == "amber"
             assert t.advance() == "red"
             t.advance()
             assert t.emergency() == "red" and t.state == "red"
             assert t.advance() == "green"
         """),
         solution=_d("""
             class TrafficLight:
                 _next = {"red": "green", "green": "amber", "amber": "red"}

                 def __init__(self):
                     self.state = "red"

                 def advance(self):
                     self.state = self._next[self.state]
                     return self.state

                 def emergency(self):
                     self.state = "red"
                     return self.state
         """)),
    dict(id="c066", entry="vending_machine",
         prompt="Write a Python function `vending_machine(events: list[str]) -> list[str]` simulating a machine "
                "that sells one item for 3 coins. Events: 'coin' adds one coin to the credit; 'push' dispenses "
                "if credit >= 3 (subtract 3, output 'item') and otherwise outputs 'need N' where N is the "
                "missing number of coins; 'refund' outputs 'refund N' with the current credit (even when N is "
                "0) and sets credit to 0. 'coin' produces no output. Return all outputs in order.",
         tests=_d("""
             assert vending_machine(["coin", "push"]) == ["need 2"]
             assert vending_machine(["coin", "coin", "coin", "push"]) == ["item"]
             assert vending_machine(["coin"] * 5 + ["push", "refund"]) == ["item", "refund 2"]
             assert vending_machine(["refund"]) == ["refund 0"]
             assert vending_machine([]) == []
         """),
         solution=_d("""
             def vending_machine(events):
                 credit = 0
                 out = []
                 for e in events:
                     if e == "coin":
                         credit += 1
                     elif e == "push":
                         if credit >= 3:
                             credit -= 3
                             out.append("item")
                         else:
                             out.append(f"need {3 - credit}")
                     elif e == "refund":
                         out.append(f"refund {credit}")
                         credit = 0
                 return out
         """)),
    dict(id="c067", entry="matches_pattern",
         prompt="Write a Python function `matches_pattern(s: str, p: str) -> bool` implementing a simple wildcard "
                "match over the whole string: '?' in `p` matches exactly one character and '*' matches any "
                "sequence of characters, including the empty one. Every other character matches itself.",
         tests=_d("""
             assert matches_pattern("abc", "a?c") is True
             assert matches_pattern("abc", "a*") is True
             assert matches_pattern("abc", "*d") is False
             assert matches_pattern("", "*") is True
             assert matches_pattern("", "?") is False
             assert matches_pattern("adceb", "*a*b") is True
             assert matches_pattern("acdcb", "a*c?b") is False
         """),
         solution=_d("""
             def matches_pattern(s, p):
                 dp = [False] * (len(p) + 1)
                 dp[0] = True
                 for j in range(1, len(p) + 1):
                     dp[j] = dp[j - 1] and p[j - 1] == "*"
                 for c in s:
                     new = [False] * (len(p) + 1)
                     for j in range(1, len(p) + 1):
                         if p[j - 1] == "*":
                             new[j] = new[j - 1] or dp[j]
                         elif p[j - 1] == "?" or p[j - 1] == c:
                             new[j] = dp[j - 1]
                     dp = new
                 return dp[len(p)]
         """)),
    dict(id="c068", entry="evaluate_rpn",
         prompt="Write a Python function `evaluate_rpn(tokens: list[str]) -> int` that evaluates an expression in "
                "reverse Polish notation. Tokens are integers (possibly negative, e.g. '-3') or the operators "
                "'+', '-', '*', '/'. Division truncates toward zero (so -7 / 2 is -3). The expression is valid.",
         tests=_d("""
             assert evaluate_rpn(["2", "1", "+", "3", "*"]) == 9
             assert evaluate_rpn(["4", "13", "5", "/", "+"]) == 6
             assert evaluate_rpn(["-7", "2", "/"]) == -3
             assert evaluate_rpn(["42"]) == 42
             assert evaluate_rpn(["3", "-4", "-"]) == 7
         """),
         solution=_d("""
             def evaluate_rpn(tokens):
                 st = []
                 for t in tokens:
                     if t in ("+", "-", "*", "/"):
                         b = st.pop()
                         a = st.pop()
                         if t == "+":
                             st.append(a + b)
                         elif t == "-":
                             st.append(a - b)
                         elif t == "*":
                             st.append(a * b)
                         else:
                             q = abs(a) // abs(b)
                             st.append(q if (a >= 0) == (b >= 0) else -q)
                     else:
                         st.append(int(t))
                 return st[0]
         """)),
    dict(id="c069", entry="calculate",
         prompt="Write a Python function `calculate(expr: str) -> int` that evaluates an arithmetic expression "
                "containing non-negative integers, '+', '-', '*', parentheses and spaces, with the usual "
                "precedence ('*' before '+' and '-', which are left-associative). There is no unary minus and "
                "no division. Do not use eval or exec.",
         tests=_d("""
             assert calculate("1 + 2 * 3") == 7
             assert calculate("(1 + 2) * 3") == 9
             assert calculate("10 - 4 - 3") == 3
             assert calculate("2 * (3 + 4) * 5") == 70
             assert calculate("42") == 42
             assert calculate("((7))") == 7
         """),
         solution=_d("""
             def calculate(expr):
                 toks = []
                 i = 0
                 while i < len(expr):
                     c = expr[i]
                     if c.isdigit():
                         j = i
                         while j < len(expr) and expr[j].isdigit():
                             j += 1
                         toks.append(int(expr[i:j]))
                         i = j
                         continue
                     if c in "+-*()":
                         toks.append(c)
                     i += 1
                 pos = 0

                 def peek():
                     return toks[pos] if pos < len(toks) else None

                 def eat():
                     nonlocal pos
                     pos += 1
                     return toks[pos - 1]

                 def atom():
                     t = eat()
                     if t == "(":
                         v = add()
                         eat()
                         return v
                     return t

                 def mul():
                     v = atom()
                     while peek() == "*":
                         eat()
                         v *= atom()
                     return v

                 def add():
                     v = mul()
                     while peek() in ("+", "-"):
                         if eat() == "+":
                             v += mul()
                         else:
                             v -= mul()
                     return v

                 return add()
         """)),
    dict(id="c070", entry="parse_csv_line",
         prompt="Write a Python function `parse_csv_line(line: str) -> list[str]` that splits one line of CSV "
                "into fields. Fields are separated by commas. A field may be enclosed in double quotes, in "
                "which case it may contain commas, and a doubled quote '\"\"' inside it stands for one quote "
                "character. Unquoted fields are taken literally (no trimming). An empty line gives [''].",
         tests=_d('''
             assert parse_csv_line("a,b,c") == ["a", "b", "c"]
             assert parse_csv_line('x,"y,z",w') == ["x", "y,z", "w"]
             assert parse_csv_line('"he said ""hi""",2') == ['he said "hi"', "2"]
             assert parse_csv_line("") == [""]
             assert parse_csv_line("a,,b,") == ["a", "", "b", ""]
             assert parse_csv_line(" a , b") == [" a ", " b"]
         '''),
         solution=_d("""
             import csv

             def parse_csv_line(line):
                 return next(csv.reader([line])) if line else [""]
         """)),
    dict(id="c071", entry="parse_ini",
         prompt="Write a Python function `parse_ini(text: str) -> dict[str, dict[str, str]]` that parses a small "
                "INI file. Lines '[name]' start a section. Lines 'key = value' (spaces around key and value are "
                "stripped; split at the first '=') belong to the current section; key-value lines before any "
                "section go in section ''. Blank lines and lines starting with ';' or '#' (after leading "
                "spaces) are ignored. A repeated key in one section keeps the last value. Only sections that "
                "appear (or '' if it received a key) are present.",
         tests=_d("""
             text = "top = 1\\n[server]\\nhost = example\\nport=8080\\n; comment\\n\\n[client]\\n  # note\\nretries = 3\\nretries = 5\\nurl = a=b\\n"
             assert parse_ini(text) == {"": {"top": "1"}, "server": {"host": "example", "port": "8080"}, "client": {"retries": "5", "url": "a=b"}}
             assert parse_ini("") == {}
             assert parse_ini("[empty]\\n") == {"empty": {}}
         """),
         solution=_d("""
             def parse_ini(text):
                 out = {}
                 section = ""
                 for raw in text.splitlines():
                     line = raw.strip()
                     if not line or line[0] in ";#":
                         continue
                     if line.startswith("[") and line.endswith("]"):
                         section = line[1:-1]
                         out.setdefault(section, {})
                         continue
                     key, _, value = line.partition("=")
                     out.setdefault(section, {})[key.strip()] = value.strip()
                 return out
         """)),
    dict(id="c072", entry="tokenize_expression",
         prompt="Write a Python function `tokenize_expression(s: str) -> list[str]` that splits an expression "
                "into tokens: identifiers (a letter or '_' followed by letters, digits or '_'), numbers (digits "
                "with an optional single '.' followed by more digits, like '3.14'), the two-character operators "
                "'==', '!=', '<=', '>=', and single characters from '+-*/()<>=,'. Spaces separate tokens and "
                "are dropped. Raise ValueError on any other character.",
         tests=_d("""
             assert tokenize_expression("x1 + 3.14*(y_2-1)") == ["x1", "+", "3.14", "*", "(", "y_2", "-", "1", ")"]
             assert tokenize_expression("a<=b != c") == ["a", "<=", "b", "!=", "c"]
             assert tokenize_expression("f(a, b)") == ["f", "(", "a", ",", "b", ")"]
             assert tokenize_expression("") == []
             assert tokenize_expression("a=b==c") == ["a", "=", "b", "==", "c"]
             try:
                 tokenize_expression("a $ b")
                 raise AssertionError("expected ValueError")
             except ValueError:
                 pass
         """),
         solution=_d("""
             import re

             _TOKEN = re.compile(r"\\s*(?:([A-Za-z_]\\w*)|(\\d+(?:\\.\\d+)?)|(==|!=|<=|>=)|([-+*/()<>=,]))")

             def tokenize_expression(s):
                 out = []
                 pos = 0
                 s = s.rstrip()
                 while pos < len(s):
                     m = _TOKEN.match(s, pos)
                     if not m or m.end() == pos:
                         raise ValueError(s[pos:])
                     out.append(next(g for g in m.groups() if g is not None))
                     pos = m.end()
                 return out
         """)),
    dict(id="c073", entry="group_by_key",
         prompt="Write a Python function `group_by_key(rows: list[dict], key: str) -> dict` that groups the "
                "dictionaries in `rows` by the value they have under `key`, returning a dictionary from that "
                "value to the list of rows having it, in input order. Rows that lack `key` are skipped.",
         tests=_d("""
             rows = [{"t": "a", "v": 1}, {"t": "b", "v": 2}, {"v": 3}, {"t": "a", "v": 4}]
             assert group_by_key(rows, "t") == {"a": [{"t": "a", "v": 1}, {"t": "a", "v": 4}], "b": [{"t": "b", "v": 2}]}
             assert group_by_key([], "t") == {}
             assert group_by_key([{"x": 1}], "t") == {}
         """),
         solution=_d("""
             def group_by_key(rows, key):
                 out = {}
                 for r in rows:
                     if key in r:
                         out.setdefault(r[key], []).append(r)
                 return out
         """)),
    dict(id="c074", entry="invert_dict",
         prompt="Write a Python function `invert_dict(d: dict) -> dict` that returns a dictionary mapping each "
                "value of `d` to a sorted list of the keys that had that value. Keys are mutually comparable "
                "and values are hashable.",
         tests=_d("""
             assert invert_dict({"a": 1, "b": 2, "c": 1}) == {1: ["a", "c"], 2: ["b"]}
             assert invert_dict({}) == {}
             assert invert_dict({3: "x", 1: "x", 2: "y"}) == {"x": [1, 3], "y": [2]}
         """),
         solution=_d("""
             def invert_dict(d):
                 out = {}
                 for k, v in d.items():
                     out.setdefault(v, []).append(k)
                 return {v: sorted(ks) for v, ks in out.items()}
         """)),
    dict(id="c075", entry="deep_merge",
         prompt="Write a Python function `deep_merge(a: dict, b: dict) -> dict` that returns a new dictionary "
                "combining `a` and `b`: for a key in both where both values are dictionaries, merge them "
                "recursively; otherwise the value from `b` wins. Neither input may be modified.",
         tests=_d("""
             a = {"x": 1, "n": {"p": 1, "q": {"r": 1}}}
             b = {"y": 2, "n": {"q": {"s": 2}, "p": 9}}
             assert deep_merge(a, b) == {"x": 1, "y": 2, "n": {"p": 9, "q": {"r": 1, "s": 2}}}
             assert a == {"x": 1, "n": {"p": 1, "q": {"r": 1}}}
             assert b == {"y": 2, "n": {"q": {"s": 2}, "p": 9}}
             assert deep_merge({"k": {"a": 1}}, {"k": 5}) == {"k": 5}
             assert deep_merge({}, {}) == {}
         """),
         solution=_d("""
             import copy

             def deep_merge(a, b):
                 out = copy.deepcopy(a)
                 for k, v in b.items():
                     if isinstance(out.get(k), dict) and isinstance(v, dict):
                         out[k] = deep_merge(out[k], v)
                     else:
                         out[k] = copy.deepcopy(v)
                 return out
         """)),
    dict(id="c076", entry="flatten_dict",
         prompt="Write a Python function `flatten_dict(d: dict, sep: str = '.') -> dict` that flattens nested "
                "dictionaries into one level, joining keys with `sep`: {'a': {'b': 1}} becomes {'a.b': 1}. "
                "Keys are strings. Non-dictionary values (including lists) are kept as they are. An empty "
                "nested dictionary disappears.",
         tests=_d("""
             assert flatten_dict({"a": {"b": 1, "c": {"d": 2}}, "e": 3}) == {"a.b": 1, "a.c.d": 2, "e": 3}
             assert flatten_dict({}) == {}
             assert flatten_dict({"a": {"b": [1, 2]}}, sep="/") == {"a/b": [1, 2]}
             assert flatten_dict({"a": {}, "b": 1}) == {"b": 1}
         """),
         solution=_d("""
             def flatten_dict(d, sep="."):
                 out = {}
                 for k, v in d.items():
                     if isinstance(v, dict):
                         for k2, v2 in flatten_dict(v, sep).items():
                             out[k + sep + k2] = v2
                     else:
                         out[k] = v
                 return out
         """)),
    dict(id="c077", entry="top_k_frequent",
         prompt="Write a Python function `top_k_frequent(words: list[str], k: int) -> list[str]` that returns the "
                "`k` most frequent words, ordered by decreasing frequency and, for equal frequency, "
                "alphabetically. If there are fewer than k distinct words, return all of them.",
         tests=_d("""
             assert top_k_frequent(["i", "love", "code", "i", "love", "python"], 2) == ["i", "love"]
             assert top_k_frequent(["b", "a", "c"], 2) == ["a", "b"]
             assert top_k_frequent([], 3) == []
             assert top_k_frequent(["x", "y", "x"], 5) == ["x", "y"]
         """),
         solution=_d("""
             from collections import Counter

             def top_k_frequent(words, k):
                 c = Counter(words)
                 return sorted(c, key=lambda w: (-c[w], w))[:k]
         """)),
    dict(id="c078", entry="sort_by_multiple",
         prompt="Write a Python function `sort_by_multiple(people: list[tuple[str, int]]) -> list[tuple[str, "
                "int]]` that sorts (name, age) pairs by age descending, then by name ascending (case-"
                "insensitive), then by the original name with case (ordinary string order) as a final "
                "tie-break. Return a new list.",
         tests=_d("""
             people = [("bob", 30), ("Alice", 30), ("carl", 25), ("alice", 30)]
             assert sort_by_multiple(people) == [("Alice", 30), ("alice", 30), ("bob", 30), ("carl", 25)]
             assert sort_by_multiple([]) == []
             assert people[0] == ("bob", 30)
         """),
         solution=_d("""
             def sort_by_multiple(people):
                 return sorted(people, key=lambda p: (-p[1], p[0].lower(), p[0]))
         """)),
    dict(id="c079", entry="kth_largest",
         prompt="Write a Python function `kth_largest(xs: list[int], k: int) -> int` that returns the k-th "
                "largest element of `xs` (k = 1 is the maximum), counting duplicates separately. Raise "
                "ValueError if k is not between 1 and len(xs).",
         tests=_d("""
             assert kth_largest([3, 2, 1, 5, 6, 4], 2) == 5
             assert kth_largest([3, 2, 3, 1, 2, 4, 5, 5, 6], 4) == 4
             assert kth_largest([7], 1) == 7
             for k in (0, 2):
                 try:
                     kth_largest([1], k)
                     raise AssertionError("expected ValueError")
                 except ValueError:
                     pass
         """),
         solution=_d("""
             import heapq

             def kth_largest(xs, k):
                 if not 1 <= k <= len(xs):
                     raise ValueError("k")
                 return heapq.nlargest(k, xs)[-1]
         """)),
    dict(id="c080", entry="moving_average",
         prompt="Write a Python function `moving_average(xs: list[float], window: int) -> list[float]` that "
                "returns the average of each full window of `window` consecutive values, in order, rounded to "
                "4 decimal places with round(). If window exceeds len(xs), return []. Raise ValueError if "
                "window < 1.",
         tests=_d("""
             assert moving_average([1, 2, 3, 4, 5], 2) == [1.5, 2.5, 3.5, 4.5]
             assert moving_average([1, 2], 3) == []
             assert moving_average([1, 2, 2], 3) == [1.6667]
             assert moving_average([5], 1) == [5.0]
             try:
                 moving_average([1], 0)
                 raise AssertionError("expected ValueError")
             except ValueError:
                 pass
         """),
         solution=_d("""
             def moving_average(xs, window):
                 if window < 1:
                     raise ValueError("window")
                 return [round(sum(xs[i:i + window]) / window, 4) for i in range(len(xs) - window + 1)]
         """)),
    dict(id="c081", entry="median",
         prompt="Write a Python function `median(xs: list[float]) -> float` that returns the median of a non-"
                "empty list without modifying it: the middle value after sorting, or the mean of the two "
                "middle values for an even length. Raise ValueError for an empty list.",
         tests=_d("""
             assert median([3, 1, 2]) == 2
             assert median([4, 1, 3, 2]) == 2.5
             assert median([5]) == 5
             xs = [9, 1, 5]
             median(xs)
             assert xs == [9, 1, 5]
             try:
                 median([])
                 raise AssertionError("expected ValueError")
             except ValueError:
                 pass
         """),
         solution=_d("""
             def median(xs):
                 if not xs:
                     raise ValueError("empty")
                 s = sorted(xs)
                 n = len(s)
                 return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
         """)),
    dict(id="c082", entry="mode_values",
         prompt="Write a Python function `mode_values(xs: list[int]) -> list[int]` that returns every value that "
                "occurs most often in `xs`, sorted ascending. An empty list gives [].",
         tests=_d("""
             assert mode_values([1, 2, 2, 3]) == [2]
             assert mode_values([3, 1, 3, 1, 2]) == [1, 3]
             assert mode_values([]) == []
             assert mode_values([5, 4]) == [4, 5]
         """),
         solution=_d("""
             from collections import Counter

             def mode_values(xs):
                 if not xs:
                     return []
                 c = Counter(xs)
                 top = max(c.values())
                 return sorted(v for v, n in c.items() if n == top)
         """)),
    dict(id="c083", entry="std_dev",
         prompt="Write a Python function `std_dev(xs: list[float]) -> float` that returns the population "
                "standard deviation (divide by n, not n - 1) of a non-empty list. Raise ValueError for an "
                "empty list.",
         tests=_d("""
             assert abs(std_dev([2, 4, 4, 4, 5, 5, 7, 9]) - 2.0) < 1e-9
             assert std_dev([5]) == 0
             assert abs(std_dev([1, 2]) - 0.5) < 1e-9
             try:
                 std_dev([])
                 raise AssertionError("expected ValueError")
             except ValueError:
                 pass
         """),
         solution=_d("""
             import math

             def std_dev(xs):
                 if not xs:
                     raise ValueError("empty")
                 m = sum(xs) / len(xs)
                 return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))
         """)),
    dict(id="c084", entry="rle_compress_list",
         prompt="Write a Python function `rle_compress_list(xs: list) -> list[tuple]` that compresses runs of "
                "equal consecutive elements into (element, count) tuples, in order. An empty list gives [].",
         tests=_d("""
             assert rle_compress_list([1, 1, 2, 3, 3, 3]) == [(1, 2), (2, 1), (3, 3)]
             assert rle_compress_list([]) == []
             assert rle_compress_list(["a"]) == [("a", 1)]
             assert rle_compress_list([1, 2, 1]) == [(1, 1), (2, 1), (1, 1)]
         """),
         solution=_d("""
             def rle_compress_list(xs):
                 out = []
                 for x in xs:
                     if out and out[-1][0] == x:
                         out[-1] = (x, out[-1][1] + 1)
                     else:
                         out.append((x, 1))
                 return out
         """)),
    dict(id="c085", entry="pascal_triangle",
         prompt="Write a Python function `pascal_triangle(n: int) -> list[list[int]]` that returns the first `n` "
                "rows of Pascal's triangle, starting with [1]. For n <= 0 return [].",
         tests=_d("""
             assert pascal_triangle(1) == [[1]]
             assert pascal_triangle(4) == [[1], [1, 1], [1, 2, 1], [1, 3, 3, 1]]
             assert pascal_triangle(0) == []
             assert pascal_triangle(10)[-1][4] == 126
         """),
         solution=_d("""
             def pascal_triangle(n):
                 rows = []
                 for i in range(n):
                     row = [1] * (i + 1)
                     for j in range(1, i):
                         row[j] = rows[-1][j - 1] + rows[-1][j]
                     rows.append(row)
                 return rows
         """)),
    dict(id="c086", entry="permutations_sorted",
         prompt="Write a Python function `permutations_sorted(s: str) -> list[str]` that returns all distinct "
                "permutations of the characters of `s`, sorted in ordinary string order. The empty string has "
                "one permutation, ''.",
         tests=_d("""
             assert permutations_sorted("abc") == ["abc", "acb", "bac", "bca", "cab", "cba"]
             assert permutations_sorted("aab") == ["aab", "aba", "baa"]
             assert permutations_sorted("") == [""]
             assert len(permutations_sorted("abcdef")) == 720
         """),
         solution=_d("""
             from itertools import permutations

             def permutations_sorted(s):
                 return sorted(set("".join(p) for p in permutations(s)))
         """)),
    dict(id="c087", entry="subsets",
         prompt="Write a Python function `subsets(xs: list[int]) -> list[list[int]]` that returns all subsets of "
                "the list of distinct integers `xs`. Each subset is sorted ascending, and the list of subsets "
                "is ordered first by length and then lexicographically. The empty subset comes first.",
         tests=_d("""
             assert subsets([2, 1]) == [[], [1], [2], [1, 2]]
             assert subsets([]) == [[]]
             assert subsets([3, 1, 2]) == [[], [1], [2], [3], [1, 2], [1, 3], [2, 3], [1, 2, 3]]
             assert len(subsets(list(range(10)))) == 1024
         """),
         solution=_d("""
             from itertools import combinations

             def subsets(xs):
                 s = sorted(xs)
                 out = []
                 for r in range(len(s) + 1):
                     out.extend(list(c) for c in combinations(s, r))
                 return out
         """)),
    dict(id="c088", entry="n_queens_count",
         prompt="Write a Python function `n_queens_count(n: int) -> int` that returns the number of ways to place "
                "n queens on an n x n chessboard so that no two attack each other. n is between 1 and 9.",
         tests=_d("""
             assert n_queens_count(1) == 1
             assert n_queens_count(2) == 0
             assert n_queens_count(4) == 2
             assert n_queens_count(6) == 4
             assert n_queens_count(8) == 92
         """),
         solution=_d("""
             def n_queens_count(n):
                 def place(r, cols, d1, d2):
                     if r == n:
                         return 1
                     total = 0
                     for c in range(n):
                         if c in cols or r - c in d1 or r + c in d2:
                             continue
                         total += place(r + 1, cols | {c}, d1 | {r - c}, d2 | {r + c})
                     return total
                 return place(0, frozenset(), frozenset(), frozenset())
         """)),
    dict(id="c089", entry="generate_parentheses",
         prompt="Write a Python function `generate_parentheses(n: int) -> list[str]` that returns all strings of "
                "n pairs of correctly matched round brackets, sorted in ordinary string order ('(' sorts before "
                "')'). generate_parentheses(0) is [''].",
         tests=_d("""
             assert generate_parentheses(0) == [""]
             assert generate_parentheses(1) == ["()"]
             assert generate_parentheses(3) == ["((()))", "(()())", "(())()", "()(())", "()()()"]
             assert len(generate_parentheses(6)) == 132
         """),
         solution=_d("""
             def generate_parentheses(n):
                 out = []

                 def go(s, opened, closed):
                     if len(s) == 2 * n:
                         out.append(s)
                         return
                     if opened < n:
                         go(s + "(", opened + 1, closed)
                     if closed < opened:
                         go(s + ")", opened, closed + 1)

                 go("", 0, 0)
                 return sorted(out)
         """)),
    dict(id="c090", entry="sudoku_valid",
         prompt="Write a Python function `sudoku_valid(board: list[list[int]]) -> bool` that checks a 9x9 Sudoku "
                "grid (0 means empty) for rule violations: no digit 1-9 may repeat in any row, column or 3x3 "
                "box. Empty cells are allowed. Return True if there is no violation.",
         tests=_d("""
             empty = [[0] * 9 for _ in range(9)]
             assert sudoku_valid(empty) is True
             b = [row[:] for row in empty]; b[0][0] = 5; b[0][8] = 5
             assert sudoku_valid(b) is False
             b = [row[:] for row in empty]; b[0][0] = 5; b[8][0] = 5
             assert sudoku_valid(b) is False
             b = [row[:] for row in empty]; b[0][0] = 5; b[2][2] = 5
             assert sudoku_valid(b) is False
             b = [row[:] for row in empty]; b[0][0] = 5; b[3][3] = 5; b[0][1] = 6
             assert sudoku_valid(b) is True
             solved = [[(r * 3 + r // 3 + c) % 9 + 1 for c in range(9)] for r in range(9)]
             assert sudoku_valid(solved) is True
         """),
         solution=_d("""
             def sudoku_valid(board):
                 seen = set()
                 for r in range(9):
                     for c in range(9):
                         v = board[r][c]
                         if v == 0:
                             continue
                         keys = [("r", r, v), ("c", c, v), ("b", r // 3, c // 3, v)]
                         if any(k in seen for k in keys):
                             return False
                         seen.update(keys)
                 return True
         """)),
]

TASKS += [
    dict(id="c091", entry="compress_path",
         prompt="Write a Python function `compress_path(path: str) -> str` that simplifies an absolute Unix path: "
                "collapse repeated '/', drop '.' components, let '..' remove the previous component (at the "
                "root it does nothing), and remove any trailing '/'. The result always starts with '/' and the "
                "root is '/'. Do not use os.path.",
         tests=_d("""
             assert compress_path("/srv//data/./docs/../pics/") == "/srv/data/pics"
             assert compress_path("/../") == "/"
             assert compress_path("/") == "/"
             assert compress_path("/a/b/c/../../d") == "/a/d"
             assert compress_path("/...") == "/..."
         """),
         solution=_d("""
             def compress_path(path):
                 parts = []
                 for p in path.split("/"):
                     if p in ("", "."):
                         continue
                     if p == "..":
                         if parts:
                             parts.pop()
                     else:
                         parts.append(p)
                 return "/" + "/".join(parts)
         """)),
    dict(id="c092", entry="valid_sudoku_line",
         prompt="Write a Python function `valid_sudoku_line(xs: list[int]) -> bool` that returns True if `xs` "
                "contains each of the digits 1 to 9 exactly once (in any order) and nothing else.",
         tests=_d("""
             assert valid_sudoku_line([5, 3, 4, 6, 7, 8, 9, 1, 2]) is True
             assert valid_sudoku_line([1, 2, 3, 4, 5, 6, 7, 8, 8]) is False
             assert valid_sudoku_line([1, 2, 3]) is False
             assert valid_sudoku_line(list(range(0, 9))) is False
             assert valid_sudoku_line(list(range(1, 10)) + [1]) is False
         """),
         solution=_d("""
             def valid_sudoku_line(xs):
                 return sorted(xs) == list(range(1, 10))
         """)),
    dict(id="c093", entry="luhn_valid",
         prompt="Write a Python function `luhn_valid(number: str) -> bool` that checks a card number with the "
                "Luhn algorithm. Spaces are ignored; any other non-digit character makes it invalid, and so "
                "does having fewer than 2 digits. Starting from the rightmost digit, double every second digit "
                "(subtracting 9 from results above 9); the number is valid if the total is a multiple of 10.",
         tests=_d("""
             assert luhn_valid("4539 3195 0343 6467") is True
             assert luhn_valid("8273 1232 7352 0569") is False
             assert luhn_valid("0") is False
             assert luhn_valid("059") is True
             assert luhn_valid("055a 444 285") is False
             assert luhn_valid("0 0") is True
         """),
         solution=_d("""
             def luhn_valid(number):
                 s = number.replace(" ", "")
                 if len(s) < 2 or not all(c in "0123456789" for c in s):
                     return False
                 total = 0
                 for i, c in enumerate(reversed(s)):
                     d = int(c)
                     if i % 2 == 1:
                         d *= 2
                         if d > 9:
                             d -= 9
                     total += d
                 return total % 10 == 0
         """)),
    dict(id="c094", entry="isbn10_valid",
         prompt="Write a Python function `isbn10_valid(s: str) -> bool` that validates an ISBN-10. Hyphens are "
                "ignored. After removing them there must be exactly 10 characters: nine digits followed by a "
                "digit or 'X' (meaning 10). It is valid if the sum of each digit times its weight (10 for the "
                "first character down to 1 for the last) is divisible by 11.",
         tests=_d("""
             assert isbn10_valid("3-598-21508-8") is True
             assert isbn10_valid("3-598-21508-9") is False
             assert isbn10_valid("3-598-21507-X") is True
             assert isbn10_valid("3-598-2X507-9") is False
             assert isbn10_valid("359821507") is False
             assert isbn10_valid("3598215088") is True
         """),
         solution=_d("""
             def isbn10_valid(s):
                 t = s.replace("-", "")
                 if len(t) != 10 or not t[:9].isdigit() or not (t[9].isdigit() or t[9] == "X"):
                     return False
                 vals = [int(c) for c in t[:9]] + [10 if t[9] == "X" else int(t[9])]
                 return sum(v * w for v, w in zip(vals, range(10, 0, -1))) % 11 == 0
         """)),
    dict(id="c095", entry="human_bytes",
         prompt="Write a Python function `human_bytes(n: int) -> str` that formats a non-negative byte count "
                "using binary units: below 1024 return e.g. '512 B'; otherwise divide by 1024 repeatedly and "
                "use the largest unit among KiB, MiB, GiB, TiB for which the value is at least 1, formatted "
                "with exactly one decimal place, e.g. '1.5 KiB'. Values of 1024 TiB or more stay in TiB.",
         tests=_d("""
             assert human_bytes(0) == "0 B"
             assert human_bytes(1023) == "1023 B"
             assert human_bytes(1024) == "1.0 KiB"
             assert human_bytes(1536) == "1.5 KiB"
             assert human_bytes(5 * 1024 ** 3) == "5.0 GiB"
             assert human_bytes(2048 * 1024 ** 4) == "2048.0 TiB"
         """),
         solution=_d("""
             def human_bytes(n):
                 if n < 1024:
                     return f"{n} B"
                 value = float(n)
                 for unit in ["KiB", "MiB", "GiB", "TiB"]:
                     value /= 1024
                     if value < 1024 or unit == "TiB":
                         return f"{value:.1f} {unit}"
         """)),
    dict(id="c096", entry="seconds_to_hms",
         prompt="Write a Python function `seconds_to_hms(seconds: int) -> str` that formats a non-negative number "
                "of seconds as 'H:MM:SS', where hours are not padded and may exceed 24, and minutes and "
                "seconds are two digits.",
         tests=_d("""
             assert seconds_to_hms(0) == "0:00:00"
             assert seconds_to_hms(59) == "0:00:59"
             assert seconds_to_hms(3661) == "1:01:01"
             assert seconds_to_hms(90000) == "25:00:00"
         """),
         solution=_d("""
             def seconds_to_hms(seconds):
                 h, rest = divmod(seconds, 3600)
                 m, s = divmod(rest, 60)
                 return f"{h}:{m:02d}:{s:02d}"
         """)),
    dict(id="c097", entry="number_to_words",
         prompt="Write a Python function `number_to_words(n: int) -> str` that writes an integer from 0 to 999 in "
                "British English words, lower case: 'zero', 'seven', 'thirteen', 'forty-two' (hyphen between "
                "tens and units), 'one hundred', 'one hundred and five', 'nine hundred and ninety-nine'.",
         tests=_d("""
             assert number_to_words(0) == "zero"
             assert number_to_words(13) == "thirteen"
             assert number_to_words(42) == "forty-two"
             assert number_to_words(100) == "one hundred"
             assert number_to_words(105) == "one hundred and five"
             assert number_to_words(999) == "nine hundred and ninety-nine"
             assert number_to_words(870) == "eight hundred and seventy"
         """),
         solution=_d("""
             ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                     "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
                     "eighteen", "nineteen"]
             TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

             def _below_100(n):
                 if n < 20:
                     return ONES[n]
                 t, u = divmod(n, 10)
                 return TENS[t] + ("-" + ONES[u] if u else "")

             def number_to_words(n):
                 if n < 100:
                     return _below_100(n)
                 h, rest = divmod(n, 100)
                 out = ONES[h] + " hundred"
                 return out + (" and " + _below_100(rest) if rest else "")
         """)),
    dict(id="c098", entry="ordinal",
         prompt="Write a Python function `ordinal(n: int) -> str` that returns the English ordinal of a non-"
                "negative integer: '1st', '2nd', '3rd', '4th', with 11, 12 and 13 (and 111, 112, 113, ...) "
                "taking 'th'.",
         tests=_d("""
             assert ordinal(1) == "1st"
             assert ordinal(2) == "2nd"
             assert ordinal(3) == "3rd"
             assert ordinal(4) == "4th"
             assert ordinal(11) == "11th"
             assert ordinal(112) == "112th"
             assert ordinal(21) == "21st"
             assert ordinal(0) == "0th"
         """),
         solution=_d("""
             def ordinal(n):
                 if n % 100 in (11, 12, 13):
                     return f"{n}th"
                 return f"{n}" + {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
         """)),
    dict(id="c099", entry="mask_card",
         prompt="Write a Python function `mask_card(number: str) -> str` that replaces every digit of `number` "
                "except the last four digits with '#', keeping every non-digit character (spaces, hyphens) "
                "unchanged and in place. If there are four digits or fewer, return the input unchanged.",
         tests=_d("""
             assert mask_card("4539 3195 0343 6467") == "#### #### #### 6467"
             assert mask_card("1234") == "1234"
             assert mask_card("12-345") == "#2-345"
             assert mask_card("") == ""
         """),
         solution=_d("""
             def mask_card(number):
                 digits = sum(c.isdigit() for c in number)
                 to_mask = digits - 4
                 out = []
                 for c in number:
                     if c.isdigit() and to_mask > 0:
                         out.append("#")
                         to_mask -= 1
                     else:
                         out.append(c)
                 return "".join(out)
         """)),
    dict(id="c100", entry="slugify",
         prompt="Write a Python function `slugify(title: str) -> str` that turns a title into a URL slug: lower-"
                "case it, replace every run of characters that are not ASCII letters or digits with a single "
                "'-', and strip '-' from both ends. A title with no ASCII letters or digits gives ''.",
         tests=_d("""
             assert slugify("Hello, World!") == "hello-world"
             assert slugify("  Spaces   and--dashes ") == "spaces-and-dashes"
             assert slugify("C++ in 2026") == "c-in-2026"
             assert slugify("!!!") == ""
             assert slugify("Caf\\u00e9 au lait") == "caf-au-lait"
         """),
         solution=_d("""
             import re

             def slugify(title):
                 return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
         """)),
    dict(id="c101", entry="find_duplicates",
         prompt="Write a Python function `find_duplicates(xs: list) -> list` that returns the elements that "
                "occur more than once in `xs`, each listed once, in the order in which their second occurrence "
                "appears.",
         tests=_d("""
             assert find_duplicates([1, 2, 3, 2, 1, 2]) == [2, 1]
             assert find_duplicates([]) == []
             assert find_duplicates(["a", "b"]) == []
             assert find_duplicates([5, 5, 5]) == [5]
         """),
         solution=_d("""
             def find_duplicates(xs):
                 seen, out = set(), []
                 for x in xs:
                     if x in seen and x not in out:
                         out.append(x)
                     seen.add(x)
                 return out
         """)),
    dict(id="c102", entry="rotate_list",
         prompt="Write a Python function `rotate_list(xs: list, k: int) -> list` that returns a new list with the "
                "elements rotated right by `k` positions (k may be negative, meaning left, and may exceed the "
                "length). An empty list gives [].",
         tests=_d("""
             assert rotate_list([1, 2, 3, 4, 5], 2) == [4, 5, 1, 2, 3]
             assert rotate_list([1, 2, 3], -1) == [2, 3, 1]
             assert rotate_list([1, 2, 3], 7) == [3, 1, 2]
             assert rotate_list([], 3) == []
             xs = [1, 2]
             rotate_list(xs, 1)
             assert xs == [1, 2]
         """),
         solution=_d("""
             def rotate_list(xs, k):
                 if not xs:
                     return []
                 k %= len(xs)
                 return xs[-k:] + xs[:-k] if k else list(xs)
         """)),
    dict(id="c103", entry="interleave",
         prompt="Write a Python function `interleave(*lists: list) -> list` that takes any number of lists and "
                "returns their elements interleaved: first element of each list in argument order, then the "
                "second of each, and so on; shorter lists simply run out.",
         tests=_d("""
             assert interleave([1, 2, 3], ["a", "b"]) == [1, "a", 2, "b", 3]
             assert interleave() == []
             assert interleave([1, 2]) == [1, 2]
             assert interleave([], [1], [2, 3]) == [1, 2, 3]
         """),
         solution=_d("""
             def interleave(*lists):
                 out = []
                 longest = max((len(l) for l in lists), default=0)
                 for i in range(longest):
                     for l in lists:
                         if i < len(l):
                             out.append(l[i])
                 return out
         """)),
    dict(id="c104", entry="pairwise_diffs",
         prompt="Write a Python function `pairwise_diffs(xs: list[int]) -> list[int]` that returns the "
                "differences between consecutive elements, xs[i + 1] - xs[i]. Lists shorter than 2 give [].",
         tests=_d("""
             assert pairwise_diffs([1, 4, 9, 16]) == [3, 5, 7]
             assert pairwise_diffs([5]) == []
             assert pairwise_diffs([]) == []
             assert pairwise_diffs([3, 1]) == [-2]
         """),
         solution=_d("""
             def pairwise_diffs(xs):
                 return [b - a for a, b in zip(xs, xs[1:])]
         """)),
    dict(id="c105", entry="trap_rain_water",
         prompt="Write a Python function `trap_rain_water(heights: list[int]) -> int` that, given non-negative "
                "bar heights of width 1, returns how many units of rain water are trapped between the bars.",
         tests=_d("""
             assert trap_rain_water([0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1]) == 6
             assert trap_rain_water([4, 2, 0, 3, 2, 5]) == 9
             assert trap_rain_water([]) == 0
             assert trap_rain_water([1, 2, 3]) == 0
             assert trap_rain_water([3, 0, 3]) == 3
         """),
         solution=_d("""
             def trap_rain_water(heights):
                 left, right = 0, len(heights) - 1
                 lmax = rmax = water = 0
                 while left < right:
                     if heights[left] < heights[right]:
                         lmax = max(lmax, heights[left])
                         water += lmax - heights[left]
                         left += 1
                     else:
                         rmax = max(rmax, heights[right])
                         water += rmax - heights[right]
                         right -= 1
                 return water
         """)),
    dict(id="c106", entry="product_except_self",
         prompt="Write a Python function `product_except_self(xs: list[int]) -> list[int]` that returns a list "
                "whose element i is the product of every element of `xs` except xs[i], without using division "
                "(the input may contain zeros). An empty list gives [].",
         tests=_d("""
             assert product_except_self([1, 2, 3, 4]) == [24, 12, 8, 6]
             assert product_except_self([0, 1, 2]) == [2, 0, 0]
             assert product_except_self([0, 0]) == [0, 0]
             assert product_except_self([5]) == [1]
             assert product_except_self([]) == []
         """),
         solution=_d("""
             def product_except_self(xs):
                 n = len(xs)
                 out = [1] * n
                 acc = 1
                 for i in range(n):
                     out[i] = acc
                     acc *= xs[i]
                 acc = 1
                 for i in range(n - 1, -1, -1):
                     out[i] *= acc
                     acc *= xs[i]
                 return out
         """)),
    dict(id="c107", entry="longest_unique_substring",
         prompt="Write a Python function `longest_unique_substring(s: str) -> int` that returns the length of the "
                "longest contiguous substring of `s` with no repeated characters.",
         tests=_d("""
             assert longest_unique_substring("abcabcbb") == 3
             assert longest_unique_substring("bbbbb") == 1
             assert longest_unique_substring("pwwkew") == 3
             assert longest_unique_substring("") == 0
             assert longest_unique_substring("abba") == 2
         """),
         solution=_d("""
             def longest_unique_substring(s):
                 last = {}
                 start = best = 0
                 for i, c in enumerate(s):
                     if c in last and last[c] >= start:
                         start = last[c] + 1
                     last[c] = i
                     best = max(best, i - start + 1)
                 return best
         """)),
    dict(id="c108", entry="is_subsequence",
         prompt="Write a Python function `is_subsequence(small: str, big: str) -> bool` that returns True if the "
                "characters of `small` appear in `big` in the same order (not necessarily contiguously). The "
                "empty string is a subsequence of every string.",
         tests=_d("""
             assert is_subsequence("abc", "ahbgdc") is True
             assert is_subsequence("axc", "ahbgdc") is False
             assert is_subsequence("", "x") is True
             assert is_subsequence("a", "") is False
             assert is_subsequence("aa", "a") is False
         """),
         solution=_d("""
             def is_subsequence(small, big):
                 it = iter(big)
                 return all(c in it for c in small)
         """)),
    dict(id="c109", entry="count_substring_overlapping",
         prompt="Write a Python function `count_substring_overlapping(s: str, sub: str) -> int` that counts how "
                "many times the non-empty string `sub` occurs in `s`, counting overlapping occurrences (so 'aa' "
                "occurs twice in 'aaa').",
         tests=_d("""
             assert count_substring_overlapping("aaa", "aa") == 2
             assert count_substring_overlapping("abcabc", "abc") == 2
             assert count_substring_overlapping("abc", "d") == 0
             assert count_substring_overlapping("", "a") == 0
             assert count_substring_overlapping("aaaa", "a") == 4
         """),
         solution=_d("""
             def count_substring_overlapping(s, sub):
                 return sum(1 for i in range(len(s) - len(sub) + 1) if s.startswith(sub, i))
         """)),
    dict(id="c110", entry="tree_depth",
         prompt="Binary trees are given as nested tuples: None is an empty tree and (value, left, right) is a "
                "node. Write a Python function `tree_depth(tree) -> int` that returns the number of nodes on "
                "the longest path from the root down to a leaf; the empty tree has depth 0.",
         tests=_d("""
             assert tree_depth(None) == 0
             assert tree_depth((1, None, None)) == 1
             assert tree_depth((1, (2, (4, None, None), None), (3, None, None))) == 3
             assert tree_depth((1, None, (2, None, (3, None, (4, None, None))))) == 4
         """),
         solution=_d("""
             def tree_depth(tree):
                 if tree is None:
                     return 0
                 return 1 + max(tree_depth(tree[1]), tree_depth(tree[2]))
         """)),
    dict(id="c111", entry="inorder",
         prompt="Binary trees are given as nested tuples: None is an empty tree and (value, left, right) is a "
                "node. Write a Python function `inorder(tree) -> list` that returns the values in in-order "
                "(left subtree, node, right subtree).",
         tests=_d("""
             assert inorder(None) == []
             assert inorder((2, (1, None, None), (3, None, None))) == [1, 2, 3]
             assert inorder((5, (3, (1, None, None), (4, None, None)), (8, None, (9, None, None)))) == [1, 3, 4, 5, 8, 9]
         """),
         solution=_d("""
             def inorder(tree):
                 if tree is None:
                     return []
                 v, l, r = tree
                 return inorder(l) + [v] + inorder(r)
         """)),
    dict(id="c112", entry="is_bst",
         prompt="Binary trees are given as nested tuples: None is an empty tree and (value, left, right) is a "
                "node with an integer value. Write a Python function `is_bst(tree) -> bool` that returns True "
                "if the tree is a binary search tree: every value in a node's left subtree is strictly less "
                "than the node's value and every value in its right subtree is strictly greater. The empty "
                "tree is a BST.",
         tests=_d("""
             assert is_bst(None) is True
             assert is_bst((2, (1, None, None), (3, None, None))) is True
             assert is_bst((5, (1, None, None), (4, (3, None, None), (6, None, None)))) is False
             assert is_bst((5, (3, None, (6, None, None)), (8, None, None))) is False
             assert is_bst((2, (2, None, None), None)) is False
         """),
         solution=_d("""
             def is_bst(tree, lo=None, hi=None):
                 if tree is None:
                     return True
                 v, l, r = tree
                 if (lo is not None and v <= lo) or (hi is not None and v >= hi):
                     return False
                 return is_bst(l, lo, v) and is_bst(r, v, hi)
         """)),
    dict(id="c113", entry="MinStack",
         prompt="Write a Python class `MinStack` with methods `push(x)`, `pop()` (removes and returns the top "
                "item), `top()` (returns the top item) and `get_min()` (returns the smallest item currently in "
                "the stack), each running in constant time. pop, top and get_min raise IndexError on an empty "
                "stack.",
         tests=_d("""
             s = MinStack()
             s.push(-2); s.push(0); s.push(-3)
             assert s.get_min() == -3
             assert s.pop() == -3
             assert s.top() == 0
             assert s.get_min() == -2
             s.push(-2)
             s.pop()
             assert s.get_min() == -2
             s.pop(); s.pop()
             for m in (s.pop, s.top, s.get_min):
                 try:
                     m()
                     raise AssertionError("expected IndexError")
                 except IndexError:
                     pass
         """),
         solution=_d("""
             class MinStack:
                 def __init__(self):
                     self._s = []

                 def push(self, x):
                     m = x if not self._s else min(x, self._s[-1][1])
                     self._s.append((x, m))

                 def pop(self):
                     if not self._s:
                         raise IndexError("empty")
                     return self._s.pop()[0]

                 def top(self):
                     if not self._s:
                         raise IndexError("empty")
                     return self._s[-1][0]

                 def get_min(self):
                     if not self._s:
                         raise IndexError("empty")
                     return self._s[-1][1]
         """)),
    dict(id="c114", entry="RateLimiter",
         prompt="Write a Python class `RateLimiter` with `__init__(self, limit: int, window: int)` and a method "
                "`allow(t: int) -> bool`. Calls come with non-decreasing integer timestamps t (seconds). A call "
                "is allowed if fewer than `limit` previously allowed calls have timestamps in the interval "
                "(t - window, t]; allowed calls are recorded, refused ones are not.",
         tests=_d("""
             r = RateLimiter(2, 10)
             assert r.allow(0) is True
             assert r.allow(1) is True
             assert r.allow(5) is False
             assert r.allow(10) is True
             assert r.allow(10) is False
             assert r.allow(11) is True
             assert r.allow(20) is True
             q = RateLimiter(1, 1)
             assert q.allow(3) is True and q.allow(3) is False and q.allow(4) is True
         """),
         solution=_d("""
             from collections import deque

             class RateLimiter:
                 def __init__(self, limit, window):
                     self.limit = limit
                     self.window = window
                     self.times = deque()

                 def allow(self, t):
                     while self.times and self.times[0] <= t - self.window:
                         self.times.popleft()
                     if len(self.times) < self.limit:
                         self.times.append(t)
                         return True
                     return False
         """)),
    dict(id="c115", entry="Inventory",
         prompt="Write a Python class `Inventory` with methods `add(item: str, qty: int)` (qty > 0, otherwise "
                "ValueError), `remove(item: str, qty: int)` (qty > 0, otherwise ValueError; raises KeyError if "
                "the item is absent and ValueError if qty exceeds the stock; an item whose stock reaches 0 is "
                "deleted), `count(item: str) -> int` (0 if absent) and `items() -> list[tuple[str, int]]` "
                "returning (item, quantity) pairs sorted by item name.",
         tests=_d("""
             inv = Inventory()
             inv.add("bolt", 10); inv.add("nut", 5); inv.add("bolt", 2)
             assert inv.count("bolt") == 12 and inv.count("gear") == 0
             inv.remove("nut", 5)
             assert inv.items() == [("bolt", 12)]
             for bad, exc in ((lambda: inv.remove("gear", 1), KeyError), (lambda: inv.remove("bolt", 13), ValueError),
                              (lambda: inv.add("x", 0), ValueError), (lambda: inv.remove("bolt", -1), ValueError)):
                 try:
                     bad()
                     raise AssertionError("expected exception")
                 except exc:
                     pass
             assert inv.count("bolt") == 12
             inv.add("axle", 1)
             assert inv.items() == [("axle", 1), ("bolt", 12)]
         """),
         solution=_d("""
             class Inventory:
                 def __init__(self):
                     self._stock = {}

                 def add(self, item, qty):
                     if qty <= 0:
                         raise ValueError("qty")
                     self._stock[item] = self._stock.get(item, 0) + qty

                 def remove(self, item, qty):
                     if qty <= 0:
                         raise ValueError("qty")
                     if item not in self._stock:
                         raise KeyError(item)
                     if qty > self._stock[item]:
                         raise ValueError("insufficient")
                     self._stock[item] -= qty
                     if self._stock[item] == 0:
                         del self._stock[item]

                 def count(self, item):
                     return self._stock.get(item, 0)

                 def items(self):
                     return sorted(self._stock.items())
         """)),
    dict(id="c116", entry="game_of_life_step",
         prompt="Write a Python function `game_of_life_step(grid: list[list[int]]) -> list[list[int]]` that "
                "returns the next generation of Conway's Game of Life on a finite grid of 0s and 1s (cells "
                "outside the grid are dead). A live cell with 2 or 3 live neighbours (of 8) survives; a dead "
                "cell with exactly 3 becomes live; every other cell is dead. Do not modify the input.",
         tests=_d("""
             blinker = [[0, 0, 0], [1, 1, 1], [0, 0, 0]]
             assert game_of_life_step(blinker) == [[0, 1, 0], [0, 1, 0], [0, 1, 0]]
             assert blinker == [[0, 0, 0], [1, 1, 1], [0, 0, 0]]
             block = [[1, 1], [1, 1]]
             assert game_of_life_step(block) == block
             assert game_of_life_step([[1]]) == [[0]]
             assert game_of_life_step([]) == []
         """),
         solution=_d("""
             def game_of_life_step(grid):
                 rows = len(grid)
                 cols = len(grid[0]) if rows else 0
                 out = []
                 for r in range(rows):
                     row = []
                     for c in range(cols):
                         n = sum(grid[rr][cc] for rr in range(r - 1, r + 2) for cc in range(c - 1, c + 2)
                                 if (rr, cc) != (r, c) and 0 <= rr < rows and 0 <= cc < cols)
                         row.append(1 if n == 3 or (grid[r][c] and n == 2) else 0)
                     out.append(row)
                 return out
         """)),
    dict(id="c117", entry="flood_fill",
         prompt="Write a Python function `flood_fill(image: list[list[int]], r: int, c: int, color: int) -> "
                "list[list[int]]` that returns a new image where the cell (r, c) and every cell connected to it "
                "horizontally or vertically through cells of the same original colour are set to `color`. The "
                "input must not be modified. If the start cell already has `color`, return an unchanged copy.",
         tests=_d("""
             img = [[1, 1, 1], [1, 1, 0], [1, 0, 1]]
             assert flood_fill(img, 1, 1, 2) == [[2, 2, 2], [2, 2, 0], [2, 0, 1]]
             assert img == [[1, 1, 1], [1, 1, 0], [1, 0, 1]]
             assert flood_fill([[0, 0], [0, 0]], 0, 0, 0) == [[0, 0], [0, 0]]
             assert flood_fill([[5]], 0, 0, 7) == [[7]]
         """),
         solution=_d("""
             def flood_fill(image, r, c, color):
                 out = [row[:] for row in image]
                 old = out[r][c]
                 if old == color:
                     return out
                 stack = [(r, c)]
                 while stack:
                     y, x = stack.pop()
                     if 0 <= y < len(out) and 0 <= x < len(out[0]) and out[y][x] == old:
                         out[y][x] = color
                         stack.extend([(y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)])
                 return out
         """)),
    dict(id="c118", entry="min_meeting_rooms",
         prompt="Write a Python function `min_meeting_rooms(meetings: list[tuple[int, int]]) -> int` that returns "
                "the minimum number of rooms needed to hold all meetings, each given as (start, end) with start "
                "< end. A meeting ending at time t and another starting at t can share a room.",
         tests=_d("""
             assert min_meeting_rooms([(0, 30), (5, 10), (15, 20)]) == 2
             assert min_meeting_rooms([(7, 10), (2, 4)]) == 1
             assert min_meeting_rooms([]) == 0
             assert min_meeting_rooms([(1, 5), (5, 10)]) == 1
             assert min_meeting_rooms([(1, 10), (2, 9), (3, 8)]) == 3
         """),
         solution=_d("""
             import heapq

             def min_meeting_rooms(meetings):
                 ends = []
                 for s, e in sorted(meetings):
                     if ends and ends[0] <= s:
                         heapq.heapreplace(ends, e)
                     else:
                         heapq.heappush(ends, e)
                 return len(ends)
         """)),
    dict(id="c119", entry="word_ladder_length",
         prompt="Write a Python function `word_ladder_length(begin: str, end: str, words: list[str]) -> int` that "
                "returns the number of words in the shortest sequence from `begin` to `end` where each step "
                "changes exactly one letter and every word after `begin` must be in `words` (all words have the "
                "same length). Count both begin and end. Return 0 if no sequence exists (including when `end` "
                "is not in `words`). If begin == end, return 1.",
         tests=_d("""
             assert word_ladder_length("hit", "cog", ["hot", "dot", "dog", "lot", "log", "cog"]) == 5
             assert word_ladder_length("hit", "cog", ["hot", "dot", "dog", "lot", "log"]) == 0
             assert word_ladder_length("a", "c", ["a", "b", "c"]) == 2
             assert word_ladder_length("same", "same", []) == 1
         """),
         solution=_d("""
             from collections import deque

             def word_ladder_length(begin, end, words):
                 if begin == end:
                     return 1
                 pool = set(words)
                 if end not in pool:
                     return 0
                 q = deque([(begin, 1)])
                 seen = {begin}
                 while q:
                     w, d = q.popleft()
                     for i in range(len(w)):
                         for ch in "abcdefghijklmnopqrstuvwxyz":
                             nw = w[:i] + ch + w[i + 1:]
                             if nw == end:
                                 return d + 1
                             if nw in pool and nw not in seen:
                                 seen.add(nw)
                                 q.append((nw, d + 1))
                 return 0
         """)),
    dict(id="c120", entry="parse_log_levels",
         prompt="Write a Python function `parse_log_levels(lines: list[str]) -> dict[str, int]` that counts log "
                "lines by level. A line has the form 'YYYY-MM-DD HH:MM:SS LEVEL message', where LEVEL is one of "
                "DEBUG, INFO, WARNING, ERROR (upper case). Lines that do not match this form (for example a "
                "bad date shape or an unknown level) are counted under the key 'INVALID'. Only keys with a "
                "count above zero appear in the result.",
         tests=_d("""
             lines = ["2026-12-19 10:00:00 INFO started", "2026-12-19 10:00:01 ERROR disk full",
                      "2026-12-19 10:00:02 INFO ready", "garbage", "2026-12-19 10:00:03 TRACE x",
                      "26-12-19 10:00:00 INFO short date"]
             assert parse_log_levels(lines) == {"INFO": 2, "ERROR": 1, "INVALID": 3}
             assert parse_log_levels([]) == {}
             assert parse_log_levels(["2026-01-01 00:00:00 WARNING low"]) == {"WARNING": 1}
         """),
         solution=_d("""
             import re

             _LINE = re.compile(r"\\d{4}-\\d{2}-\\d{2} \\d{2}:\\d{2}:\\d{2} (DEBUG|INFO|WARNING|ERROR) .*")

             def parse_log_levels(lines):
                 out = {}
                 for line in lines:
                     m = _LINE.fullmatch(line)
                     key = m.group(1) if m else "INVALID"
                     out[key] = out.get(key, 0) + 1
                 return out
         """)),
]
