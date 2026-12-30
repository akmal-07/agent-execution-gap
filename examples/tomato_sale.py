"""A higher floor blocks a queued sale. Equality with the current floor is valid."""
from dealguard import Policy, check

old = Policy("tomato-INR-kg", 1, "minimum", 14)
new = Policy("tomato-INR-kg", 2, "minimum", 16)
approval = '{"action":"APPROVE"}'
print(check(approval, bound=old, current=new, amount=15))
print(check(approval, bound=new, current=new, amount=16))
