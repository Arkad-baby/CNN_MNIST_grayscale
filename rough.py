names=["Sam","Jon","Rob","Bran","Yigritte","Sansa"]

names_iter=iter(names)
# while True:
#     try:
#         None
#         # print(next(names_iter))

#     except StopIteration:
#         break
    
# for i in names:print(i)

import torch
logits=torch.tensor([[1,2,3],
                     [4,5,6]])
pred=torch.max(logits,0)
print(pred)