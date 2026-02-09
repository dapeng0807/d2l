import torch

# 示例数据
boxes1 = torch.tensor([[10, 10, 50, 50], [20, 20, 60, 60], [30, 30, 70, 70]], dtype=torch.float32)
boxes2 = torch.tensor([[15, 15, 55, 55], [25, 25, 65, 65]], dtype=torch.float32)

# 计算交集区域的左上角坐标
inter_upperlefts = torch.max(boxes1[:, None, :2], boxes2[:, :2])

print("Intersection upper left coordinates:")
print(inter_upperlefts)
print(inter_upperlefts.shape)


#@save
def box_iou(boxes1, boxes2):
    """计算两个锚框或边界框列表中成对的交并比"""
    box_area = lambda boxes: ((boxes[:, 2] - boxes[:, 0]) *
                              (boxes[:, 3] - boxes[:, 1]))
    # boxes1,boxes2,areas1,areas2的形状:
    # boxes1：(boxes1的数量,4),
    # boxes2：(boxes2的数量,4),
    # areas1：(boxes1的数量,),
    # areas2：(boxes2的数量,)
    areas1 = box_area(boxes1)
    areas2 = box_area(boxes2)
    # inter_upperlefts,inter_lowerrights,inters的形状:
    # (boxes1的数量,boxes2的数量,2)
    inter_upperlefts = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    inter_lowerrights = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    inters = (inter_lowerrights - inter_upperlefts).clamp(min=0)
    # inter_areasandunion_areas的形状:(boxes1的数量,boxes2的数量)
    inter_areas = inters[:, :, 0] * inters[:, :, 1]
    union_areas = areas1[:, None] + areas2 - inter_areas
    return inter_areas / union_areas



boxes1 = torch.tensor([[10, 10, 50, 50]], dtype=torch.float32)
boxes2 = torch.tensor([[15, 15, 55, 55]], dtype=torch.float32)

print(box_iou(boxes1,boxes2))