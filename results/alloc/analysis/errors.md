# Error examples (first two per case and subset; outputs truncated to 400 characters)

Problems wrong in every cell: {'math/arithmetic': 192, 'math/gsm8k_easy': 120, 'code/python_math': 94, 'code/mbpp_easy': 87}

## B right, C wrong - math/arithmetic - `arithmetic/2ds-1192` (2 such problems in the subset)
```json
{
 "case": "B right, C wrong",
 "subset": "math/arithmetic",
 "id": "arithmetic/2ds-1192",
 "count_in_subset": 2,
 "B_extracted": "50",
 "C_extracted": "10"
}
```
C_output:
```
#### 10
```

## B right, C wrong - math/arithmetic - `arithmetic/2ds-1380` (2 such problems in the subset)
```json
{
 "case": "B right, C wrong",
 "subset": "math/arithmetic",
 "id": "arithmetic/2ds-1380",
 "count_in_subset": 2,
 "B_extracted": "32",
 "C_extracted": "128"
}
```
C_output:
```
#### 128
```

## B right, C wrong - math/gsm8k_easy - `gsm8k_easy/1170` (9 such problems in the subset)
```json
{
 "case": "B right, C wrong",
 "subset": "math/gsm8k_easy",
 "id": "gsm8k_easy/1170",
 "count_in_subset": 9,
 "B_extracted": "2",
 "C_extracted": "3"
}
```
C_output:
```
#### 3
```

## B right, C wrong - math/gsm8k_easy - `gsm8k_easy/140` (9 such problems in the subset)
```json
{
 "case": "B right, C wrong",
 "subset": "math/gsm8k_easy",
 "id": "gsm8k_easy/140",
 "count_in_subset": 9,
 "B_extracted": "20",
 "C_extracted": "120000"
}
```
C_output:
```
#### 120000
```

## B right, C wrong - code/python_math - `python_math/0vVYiUxIktCtEzND` (31 such problems in the subset)
```json
{
 "case": "B right, C wrong",
 "subset": "code/python_math",
 "id": "python_math/0vVYiUxIktCtEzND",
 "count_in_subset": 31,
 "B_extracted": "def solution() -> int:\n    \"\"\"\n    Juanita had some lychee.\n    Phil took 44 from him.\n    Now Juanita has 67 lychee.\n    How many lychee Juanita had at first?\n    \"\"\"\n    lychee_total = 67\n    \n    lychee_total = lychee_total + 44\n    \n    result = lychee_total\n\n    return result",
 "C_extracted": "def solution() -> int:\n    \"\"\"\n    Juanita had some lychee.\n    Phil took 44 from him.\n    Now Juanita has 67 lychee.\n    How many lychee Juanita had at first?\n    \"\"\"\n    lychee_set = 67\n    Juanita_set = 00\n    \n    result = lychee_set - Juanita_set\n    \n\n    return result"
}
```
C_output:
```
def solution() -> int:
    """
    Juanita had some lychee.
    Phil took 44 from him.
    Now Juanita has 67 lychee.
    How many lychee Juanita had at first?
    """
    lychee_set = 67
    Juanita_set = 00
    
    result = lychee_set - Juanita_set
    

    return result
```

## B right, C wrong - code/python_math - `python_math/8QLk7wZaF9NFKrCR` (31 such problems in the subset)
```json
{
 "case": "B right, C wrong",
 "subset": "code/python_math",
 "id": "python_math/8QLk7wZaF9NFKrCR",
 "count_in_subset": 31,
 "B_extracted": "def solution() -> int:\n    \"\"\"\n    Miles wants to sunder 554 lemons among 5 friends.\n    How many would each friend obtain?\n    \"\"\"\n    lemons = 554\n    friends = 5\n    lemons_per_friend = lemons / friends\n    result = lemons_per_friend\n\n    return result",
 "C_extracted": "def solution() -> int:\n    \"\"\"\n    Miles wants to sunder 554 lemons among 5 friends.\n    How many would each friend obtain?\n    \"\"\"\n    total_gallons = 554\n    number_of_friends = 5\n    \n    per_friend = total_gallons // number_of_friends\n    \n    result = per_friend\n\n    return result"
}
```
C_output:
```
def solution() -> int:
    """
    Miles wants to sunder 554 lemons among 5 friends.
    How many would each friend obtain?
    """
    total_gallons = 554
    number_of_friends = 5
    
    per_friend = total_gallons // number_of_friends
    
    result = per_friend

    return result
```

## B right, C wrong - code/mbpp_easy - `mbpp_easy/173` (1 such problems in the subset)
```json
{
 "case": "B right, C wrong",
 "subset": "code/mbpp_easy",
 "id": "mbpp_easy/173",
 "count_in_subset": 1,
 "B_extracted": "import re\ndef remove_splchar(S):\n    result = re.sub('[\\W_]+', '', S) \n    return result",
 "C_extracted": "def remove_splchar( s):\n        return s.split(',')"
}
```
C_output:
```
def remove_splchar( s):
        return s.split(',')
```

## C right, B wrong - math/arithmetic - `arithmetic/2da-901` (3 such problems in the subset)
```json
{
 "case": "C right, B wrong",
 "subset": "math/arithmetic",
 "id": "arithmetic/2da-901",
 "count_in_subset": 3,
 "C_extracted": "77",
 "B_extracted": "150"
}
```
B_output:
```
#### 150
```

## C right, B wrong - math/arithmetic - `arithmetic/2dm-1043` (3 such problems in the subset)
```json
{
 "case": "C right, B wrong",
 "subset": "math/arithmetic",
 "id": "arithmetic/2dm-1043",
 "count_in_subset": 3,
 "C_extracted": "0",
 "B_extracted": "67"
}
```
B_output:
```
#### 67
```

## C right, B wrong - math/gsm8k_easy - `gsm8k_easy/1025` (5 such problems in the subset)
```json
{
 "case": "C right, B wrong",
 "subset": "math/gsm8k_easy",
 "id": "gsm8k_easy/1025",
 "count_in_subset": 5,
 "C_extracted": "30",
 "B_extracted": "5"
}
```
B_output:
```
#### 5
```

## C right, B wrong - math/gsm8k_easy - `gsm8k_easy/1184` (5 such problems in the subset)
```json
{
 "case": "C right, B wrong",
 "subset": "math/gsm8k_easy",
 "id": "gsm8k_easy/1184",
 "count_in_subset": 5,
 "C_extracted": "306",
 "B_extracted": "85000"
}
```
B_output:
```
#### 85000
```

## C right, B wrong - code/python_math - `python_math/0UyZ8UNGN2diyrQh` (30 such problems in the subset)
```json
{
 "case": "C right, B wrong",
 "subset": "code/python_math",
 "id": "python_math/0UyZ8UNGN2diyrQh",
 "count_in_subset": 30,
 "C_extracted": "def solution() -> int:\n    \"\"\"\n    Grace wants to share some strawberry among 21 friends.\n   .If each friend get 14 strawberry, then how many strawberry john would have?\n    \"\"\"\n    num_friends = 21\n    num_strawberry = 14\n    \n    num_strawberry_john = num_friends * num_strawberry\n    \n    result = num_strawberry_john\n\n    return result",
 "B_extracted": "def solution() -> int:\n    '''\n    Grace wants to share some strawberry among 21 friends.If each friend get 14 strawberry, then how many strawberry john would have?\n    '''\n    friends = 21\n    john_per_friend = 14\n    john_ratio = 14 / friends\n    john_ratio = john_per_friend / friends\n    result = john_ratio\n    return result"
}
```
B_output:
```
def solution() -> int:
    '''
    Grace wants to share some strawberry among 21 friends.If each friend get 14 strawberry, then how many strawberry john would have?
    '''
    friends = 21
    john_per_friend = 14
    john_ratio = 14 / friends
    john_ratio = john_per_friend / friends
    result = john_ratio
    return result
```

## C right, B wrong - code/python_math - `python_math/0v0idCX138Kif3Sx` (30 such problems in the subset)
```json
{
 "case": "C right, B wrong",
 "subset": "code/python_math",
 "id": "python_math/0v0idCX138Kif3Sx",
 "count_in_subset": 30,
 "C_extracted": "def solution() -> int:\n    \"\"\"\n    Christopher had some apple.\n    He divide each apple into 25 slices.\n    If total 190 apple slices Christopher make, then how many apple Christopher had?\n    \"\"\"\n    total_slices = 190\n    \n    Christopher_slices = total_slices / 25\n    \n    result = Christopher_slices\n\n    return result",
 "B_extracted": "def solution() -> int:\n    \"\"\"\n    Christopher had some apple.\n    He divide each apple into 25 slices.\n    If total 190 apple slices Christopher make, then how many apple Christopher had?\n    \"\"\"\n    total_slices = 190\n    num_slices_per_apple = 25\n    num_slices_per_apple_total = total_slices // num_slices_per_apple\n    result = num_slices_per_apple_total\n\n    return result"
}
```
B_output:
```
def solution() -> int:
    """
    Christopher had some apple.
    He divide each apple into 25 slices.
    If total 190 apple slices Christopher make, then how many apple Christopher had?
    """
    total_slices = 190
    num_slices_per_apple = 25
    num_slices_per_apple_total = total_slices // num_slices_per_apple
    result = num_slices_per_apple_total

    return result
```

## C right, B wrong - code/mbpp_easy - `mbpp_easy/339` (2 such problems in the subset)
```json
{
 "case": "C right, B wrong",
 "subset": "code/mbpp_easy",
 "id": "mbpp_easy/339",
 "count_in_subset": 2,
 "C_extracted": "def find_Divisor(n, m): \n    if (n == 0): return 1\n    elif (n <= m): return 2\n    elif (n == 1): return 3\n    elif (n == 2): return 4\n    else: \n      return 0",
 "B_extracted": "def find_Divisor(interval, x) : \n    ans = 0\n    for i in interval:\n        if (interval[i] < x) : \n            ans += 1\n    if (interval[i] > x) : \n        ans += 1\n    if (interval[i] < x) : \n        return : \n        return (ans) \n    return int(ans) "
}
```
B_output:
```
def find_Divisor(interval, x) : 
    ans = 0
    for i in interval:
        if (interval[i] < x) : 
            ans += 1
    if (interval[i] > x) : 
        ans += 1
    if (interval[i] < x) : 
        return : 
        return (ans) 
    return int(ans) 
```

## C right, B wrong - code/mbpp_easy - `mbpp_easy/41` (2 such problems in the subset)
```json
{
 "case": "C right, B wrong",
 "subset": "code/mbpp_easy",
 "id": "mbpp_easy/41",
 "count_in_subset": 2,
 "C_extracted": "def filter_evennumbers(numbers):\n    return list(filter(lambda x: (x % 2 == 0 or x % 2 == 0), numbers))",
 "B_extracted": "def filter_evennumbers(nums):\n    return lambda x: x % 2 == 0"
}
```
B_output:
```
def filter_evennumbers(nums):
    return lambda x: x % 2 == 0
```

## extra SFT fixed (C right, A wrong) - math/arithmetic - `arithmetic/1dc-128` (4 such problems in the subset)
```json
{
 "case": "extra SFT fixed (C right, A wrong)",
 "subset": "math/arithmetic",
 "id": "arithmetic/1dc-128",
 "count_in_subset": 4,
 "C_extracted": "4",
 "A_extracted": "74"
}
```
A_output:
```
#### 74
```

## extra SFT fixed (C right, A wrong) - math/arithmetic - `arithmetic/2da-901` (4 such problems in the subset)
```json
{
 "case": "extra SFT fixed (C right, A wrong)",
 "subset": "math/arithmetic",
 "id": "arithmetic/2da-901",
 "count_in_subset": 4,
 "C_extracted": "77",
 "A_extracted": "2"
}
```
A_output:
```
#### 2
```

## extra SFT fixed (C right, A wrong) - math/gsm8k_easy - `gsm8k_easy/1025` (6 such problems in the subset)
```json
{
 "case": "extra SFT fixed (C right, A wrong)",
 "subset": "math/gsm8k_easy",
 "id": "gsm8k_easy/1025",
 "count_in_subset": 6,
 "C_extracted": "30",
 "A_extracted": "3.3333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333"
}
```
A_output:
```
#### 3.333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333
```

## extra SFT fixed (C right, A wrong) - math/gsm8k_easy - `gsm8k_easy/1179` (6 such problems in the subset)
```json
{
 "case": "extra SFT fixed (C right, A wrong)",
 "subset": "math/gsm8k_easy",
 "id": "gsm8k_easy/1179",
 "count_in_subset": 6,
 "C_extracted": "50",
 "A_extracted": "500"
}
```
A_output:
```
#### 500
```

## extra SFT fixed (C right, A wrong) - code/python_math - `python_math/0H4G3bAn781m9ABh` (30 such problems in the subset)
```json
{
 "case": "extra SFT fixed (C right, A wrong)",
 "subset": "code/python_math",
 "id": "python_math/0H4G3bAn781m9ABh",
 "count_in_subset": 30,
 "C_extracted": "def solution() -> int:\n    \"\"\"\n    Harold wants to share some Mango among 3 friends.If each friend get 37 Mango, then how many Mango john would have?\n    \"\"\"\n    num_friends = 3\n    mango_per_friend = 37\n    \n    num_john = num_friends * mango_per_friend\n    \n    result = num_john\n\n    return result",
 "A_extracted": "def solution() -> int:\n    \"\"\"\n    Harold wants to share some Mango among 3 friends.\n    If each friend get 37 Mango, then how many Mango john would have?\n    \"\"\"\n    num_friends = 3\n    Mango_per_friend = 37\n    \n    result = Mango_per_friend\n\n    return result"
}
```
A_output:
```
def solution() -> int:
    """
    Harold wants to share some Mango among 3 friends.
    If each friend get 37 Mango, then how many Mango john would have?
    """
    num_friends = 3
    Mango_per_friend = 37
    
    result = Mango_per_friend

    return result
```

## extra SFT fixed (C right, A wrong) - code/python_math - `python_math/1okVjYk3FAePYN19` (30 such problems in the subset)
```json
{
 "case": "extra SFT fixed (C right, A wrong)",
 "subset": "code/python_math",
 "id": "python_math/1okVjYk3FAePYN19",
 "count_in_subset": 30,
 "C_extracted": "def solution() -> int:\n    \"\"\"\n    Dorothy wants to dispense 75 Biscuits among 28 friends.\n    How many would each friend earn?\n    \"\"\"\n    Biscuit_dispens = 75\n    Biscuit_dispens_per_friend = Biscuit_dispens / 28\n    result = Biscuit_dispens_per_friend\n\n    return result",
 "A_extracted": "def solution() -> int:\n    \"\"\"\n    Dorothy wants to dispense 75 Biscuits among 28 friends.\n    How many would each friend earn?\n    \"\"\"\n    total_biscuits = 75\n    friends = 28\n    \n    each_friend_earnings = total_biscuits * friends\n    \n    result = each_friend_earnings\n\n    return result"
}
```
A_output:
```
def solution() -> int:
    """
    Dorothy wants to dispense 75 Biscuits among 28 friends.
    How many would each friend earn?
    """
    total_biscuits = 75
    friends = 28
    
    each_friend_earnings = total_biscuits * friends
    
    result = each_friend_earnings

    return result
```

## extra SFT fixed (C right, A wrong) - code/mbpp_easy - `mbpp_easy/339` (2 such problems in the subset)
```json
{
 "case": "extra SFT fixed (C right, A wrong)",
 "subset": "code/mbpp_easy",
 "id": "mbpp_easy/339",
 "count_in_subset": 2,
 "C_extracted": "def find_Divisor(n, m): \n    if (n == 0): return 1\n    elif (n <= m): return 2\n    elif (n == 1): return 3\n    elif (n == 2): return 4\n    else: \n      return 0",
 "A_extracted": "def find_Divisor(n, d, n): \n    if (n <= 1): \n        return 1\n    if (n == 2): \n        return n \n    if (n % 2 == 0): \n        return (n // 2) \n    if (n == 3): \n        return (n // 2) \n    if (n == 4): \n        return (n // 2) \n    if (n == 5): \n        return (n // 2) \n    if (n == 6): \n        return (n // 2) \n    if (n == 7): \n        return (n // 2) \n    else: \n        return (n // 2) "
}
```
A_output:
```
def find_Divisor(n, d, n): 
    if (n <= 1): 
        return 1
    if (n == 2): 
        return n 
    if (n % 2 == 0): 
        return (n // 2) 
    if (n == 3): 
        return (n // 2) 
    if (n == 4): 
        return (n // 2) 
    if (n == 5): 
        return (n // 2) 
    if (n == 6): 
        return (n // 2) 
    if (n == 7): 
        return (n // 2) 
    else: 
        return (n // 2) 
```

## extra SFT fixed (C right, A wrong) - code/mbpp_easy - `mbpp_easy/41` (2 such problems in the subset)
```json
{
 "case": "extra SFT fixed (C right, A wrong)",
 "subset": "code/mbpp_easy",
 "id": "mbpp_easy/41",
 "count_in_subset": 2,
 "C_extracted": "def filter_evennumbers(numbers):\n    return list(filter(lambda x: (x % 2 == 0 or x % 2 == 0), numbers))",
 "A_extracted": "def filter_evennumbers(numbers):\n    return lambda x: x % 2 == 0"
}
```
A_output:
```
def filter_evennumbers(numbers):
    return lambda x: x % 2 == 0
```

## extra SFT broke (A right, C wrong) - math/arithmetic - `arithmetic/2dm-1117` (1 such problems in the subset)
```json
{
 "case": "extra SFT broke (A right, C wrong)",
 "subset": "math/arithmetic",
 "id": "arithmetic/2dm-1117",
 "count_in_subset": 1,
 "A_extracted": "15",
 "C_extracted": "100"
}
```
C_output:
```
#### 100
```

## extra SFT broke (A right, C wrong) - math/gsm8k_easy - `gsm8k_easy/0` (5 such problems in the subset)
```json
{
 "case": "extra SFT broke (A right, C wrong)",
 "subset": "math/gsm8k_easy",
 "id": "gsm8k_easy/0",
 "count_in_subset": 5,
 "A_extracted": "18",
 "C_extracted": "384"
}
```
C_output:
```
#### 384
```

## extra SFT broke (A right, C wrong) - math/gsm8k_easy - `gsm8k_easy/232` (5 such problems in the subset)
```json
{
 "case": "extra SFT broke (A right, C wrong)",
 "subset": "math/gsm8k_easy",
 "id": "gsm8k_easy/232",
 "count_in_subset": 5,
 "A_extracted": "75",
 "C_extracted": "102"
}
```
C_output:
```
#### 102
```

## extra SFT broke (A right, C wrong) - code/python_math - `python_math/6y5kTOBCfLiM5H5P` (26 such problems in the subset)
```json
{
 "case": "extra SFT broke (A right, C wrong)",
 "subset": "code/python_math",
 "id": "python_math/6y5kTOBCfLiM5H5P",
 "count_in_subset": 26,
 "A_extracted": "def solution() -> int:\n    \"\"\"\n    Bethany had some Pen.\n    James took 34 from him.\n    Now Bethany has 41 Pen.\n    How many Pen Bethany had in the beginning?\n    \"\"\"\n    james_pen = 34\n    james_pen = 41\n    \n    james_pen = james_pen + 34\n    \n    result = james_pen\n\n    return result",
 "C_extracted": "def solution() -> int:\n    \"\"\"\n    Bethany had some Pen.\n    James took 34 from him.\n    Now Bethany has 41 Pen.\n    How many Pen Bethany had in the beginning?\n    \"\"\"\n    james_pen = 34\n    bethany_pen = 41\n    \n    result = bethany_pen\n\n    return result"
}
```
C_output:
```
def solution() -> int:
    """
    Bethany had some Pen.
    James took 34 from him.
    Now Bethany has 41 Pen.
    How many Pen Bethany had in the beginning?
    """
    james_pen = 34
    bethany_pen = 41
    
    result = bethany_pen

    return result
```

## extra SFT broke (A right, C wrong) - code/python_math - `python_math/7DBB6CaUT2CENdPk` (26 such problems in the subset)
```json
{
 "case": "extra SFT broke (A right, C wrong)",
 "subset": "code/python_math",
 "id": "python_math/7DBB6CaUT2CENdPk",
 "count_in_subset": 26,
 "A_extracted": "def solution() -> int:\n    \"\"\"\n    Francis had 195 papaya.\n    Sherry took 28 from him.\n    Now How many papaya Francis have decreased by?\n    \"\"\"\n    papaya = 195\n    papaya = papaya - 28\n    result = papaya\n\n    return result",
 "C_extracted": "def solution() -> int:\n    \"\"\"\n    Francis had 195 papaya.\n    Sherry took 28 from him.\n    Now How many papaya Francis have decreased by?\n    \"\"\"\n    papaya = 195\n    result = papaya - papaya\n\n    return result"
}
```
C_output:
```
def solution() -> int:
    """
    Francis had 195 papaya.
    Sherry took 28 from him.
    Now How many papaya Francis have decreased by?
    """
    papaya = 195
    result = papaya - papaya

    return result
```

## extra pretraining fixed (B right, A wrong) - math/arithmetic - `arithmetic/1dc-128` (3 such problems in the subset)
```json
{
 "case": "extra pretraining fixed (B right, A wrong)",
 "subset": "math/arithmetic",
 "id": "arithmetic/1dc-128",
 "count_in_subset": 3,
 "B_extracted": "4",
 "A_extracted": "74"
}
```
A_output:
```
#### 74
```

## extra pretraining fixed (B right, A wrong) - math/arithmetic - `arithmetic/2ds-1192` (3 such problems in the subset)
```json
{
 "case": "extra pretraining fixed (B right, A wrong)",
 "subset": "math/arithmetic",
 "id": "arithmetic/2ds-1192",
 "count_in_subset": 3,
 "B_extracted": "50",
 "A_extracted": "10"
}
```
A_output:
```
#### 10
```

## extra pretraining fixed (B right, A wrong) - math/gsm8k_easy - `gsm8k_easy/1170` (10 such problems in the subset)
```json
{
 "case": "extra pretraining fixed (B right, A wrong)",
 "subset": "math/gsm8k_easy",
 "id": "gsm8k_easy/1170",
 "count_in_subset": 10,
 "B_extracted": "2",
 "A_extracted": "588"
}
```
A_output:
```
#### 588
```

## extra pretraining fixed (B right, A wrong) - math/gsm8k_easy - `gsm8k_easy/1179` (10 such problems in the subset)
```json
{
 "case": "extra pretraining fixed (B right, A wrong)",
 "subset": "math/gsm8k_easy",
 "id": "gsm8k_easy/1179",
 "count_in_subset": 10,
 "B_extracted": "50",
 "A_extracted": "500"
}
```
A_output:
```
#### 500
```

## extra pretraining fixed (B right, A wrong) - code/python_math - `python_math/0H4G3bAn781m9ABh` (33 such problems in the subset)
```json
{
 "case": "extra pretraining fixed (B right, A wrong)",
 "subset": "code/python_math",
 "id": "python_math/0H4G3bAn781m9ABh",
 "count_in_subset": 33,
 "B_extracted": "def solution() -> int:\n    '''\n    Harold wants to share some Mango among 3 friends.If each friend get 37 Mango, then how many Mango john would have?\n    '''\n    friends = 3\n    Mango_per_friend = 37\n    john_per_friend = friends * Mango_per_friend\n    result = john_per_friend\n    return result",
 "A_extracted": "def solution() -> int:\n    \"\"\"\n    Harold wants to share some Mango among 3 friends.\n    If each friend get 37 Mango, then how many Mango john would have?\n    \"\"\"\n    num_friends = 3\n    Mango_per_friend = 37\n    \n    result = Mango_per_friend\n\n    return result"
}
```
A_output:
```
def solution() -> int:
    """
    Harold wants to share some Mango among 3 friends.
    If each friend get 37 Mango, then how many Mango john would have?
    """
    num_friends = 3
    Mango_per_friend = 37
    
    result = Mango_per_friend

    return result
```

## extra pretraining fixed (B right, A wrong) - code/python_math - `python_math/0vVYiUxIktCtEzND` (33 such problems in the subset)
```json
{
 "case": "extra pretraining fixed (B right, A wrong)",
 "subset": "code/python_math",
 "id": "python_math/0vVYiUxIktCtEzND",
 "count_in_subset": 33,
 "B_extracted": "def solution() -> int:\n    \"\"\"\n    Juanita had some lychee.\n    Phil took 44 from him.\n    Now Juanita has 67 lychee.\n    How many lychee Juanita had at first?\n    \"\"\"\n    lychee_total = 67\n    \n    lychee_total = lychee_total + 44\n    \n    result = lychee_total\n\n    return result",
 "A_extracted": "def solution() -> int:\n    \"\"\"\n    Juanita had some lychee.\n    Phil took 44 from him.\n    Now Juanita has 67 lychee.\n    How many lychee Juanita had at first?\n    \"\"\"\n    lychee_total = 67\n    lychee_total = lychee_total - 44\n    result = lychee_total\n\n    return result"
}
```
A_output:
```
def solution() -> int:
    """
    Juanita had some lychee.
    Phil took 44 from him.
    Now Juanita has 67 lychee.
    How many lychee Juanita had at first?
    """
    lychee_total = 67
    lychee_total = lychee_total - 44
    result = lychee_total

    return result
```

## extra pretraining fixed (B right, A wrong) - code/mbpp_easy - `mbpp_easy/173` (1 such problems in the subset)
```json
{
 "case": "extra pretraining fixed (B right, A wrong)",
 "subset": "code/mbpp_easy",
 "id": "mbpp_easy/173",
 "count_in_subset": 1,
 "B_extracted": "import re\ndef remove_splchar(S):\n    result = re.sub('[\\W_]+', '', S) \n    return result",
 "A_extracted": "import re\ndef remove_splchar(text):\n  return (re.sub('[A-Z]', '', text))"
}
```
A_output:
```
import re
def remove_splchar(text):
  return (re.sub('[A-Z]', '', text))
```
