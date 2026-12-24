BEHAVIORS=['is_clk','is_like','is_addcart','is_order']
def core(c):
    return c.execute('''select count(*) records,count(distinct user_id) active_users,count(distinct goods_id) active_goods,sum(is_clk) clicks,sum(is_like) likes,sum(is_addcart) carts,sum(is_order) orders,count(distinct case when is_order>0 then user_id end) buyers,buyers/nullif(active_users,0) buyer_share,carts/nullif(clicks,0) cart_click_ratio,orders/nullif(clicks,0) order_click_ratio,(clicks+likes+carts+orders)/nullif(active_users,0) actions_per_user from events''').fetchdf()
