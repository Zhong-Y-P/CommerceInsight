"""Historical features. All intervals are [prediction_date-7d, prediction_date)."""
B={'click':'is_clk','like':'is_like','cart':'is_addcart','order':'is_order'}
FEATURES={}
def expression(sql,name,meaning):
    FEATURES[name]=meaning
    return f'{sql} as {name}'
def aggregate_daily(c):
    c.execute('create or replace table daily as select user_id,date,count(*) records,'+','.join(f'sum({v}) "{k}",max(case when {v}>0 then event_time end) last_{k}' for k,v in B.items())+",max(event_time) last_active,count(*) filter(where hour<6) night,count(*) filter(where hour>=6 and hour<12) morning,count(*) filter(where hour>=12 and hour<18) afternoon from events group by user_id,date")
    c.execute('create or replace table entities as select user_id,date,goods_id,case when not coalesce(attribute_conflict,false) then cat_id end cat_id,case when not coalesce(attribute_conflict,false) then brandsn end brandsn,max(is_order>0) bought,max(is_addcart>0) carted,count(*) n from events group by all')
def build(c,start,end):
    FEATURES.clear()
    c.execute(f"create or replace table dates as select range::date prediction_date from range(date '{start}',date '{end}'+interval 1 day,interval 1 day)")
    expr=[]
    for days in [1,3,7]:
        for k in B:expr.append(expression(f'sum(case when date>=prediction_date-interval {days} day then "{k}" else 0 end)',f'{k}_{days}d',f'过去{days}个自然日{k}次数'))
    for sql,name,meaning in [('sum(records)','records_7d','历史7天记录数'),('count(*)','active_days_7d','历史7天活跃天数'),('sum(click+"like"+cart+"order")/7.0','actions_daily_mean','四类行为次数总和除以7'),('sum(night)/sum(records)','night_share','0至5时记录占比'),('sum(morning)/sum(records)','morning_share','6至11时记录占比'),('sum(afternoon)/sum(records)','afternoon_share','12至17时记录占比')]:expr.append(expression(sql,name,meaning))
    for k in ['active',*B]:expr.append(expression(f'epoch(prediction_date-max(last_{k}))/3600.0',f'hours_since_{k}',f'距历史窗口内最近{k}的小时数；未发生为空'))
    c.execute('create or replace table base as select user_id,prediction_date,'+','.join(expr)+',min(date) history_min,max(date) history_max from daily join dates on date>=prediction_date-interval 7 day and date<prediction_date group by user_id,prediction_date')
    extras=[]
    for sql,name,meaning in [('count(distinct goods_id)','goods_7d','去重交互商品数'),('count(distinct cat_id)','categories_7d','去重已知无冲突品类数'),('count(distinct brandsn)','brands_7d','去重已知无冲突品牌数'),('count(distinct case when bought then goods_id end)','bought_goods_7d','去重购买商品数'),('count(distinct case when carted then goods_id end)','carted_goods_7d','去重加购商品数')]:extras.append(expression(sql,name,meaning))
    c.execute('create or replace table interests as select user_id,prediction_date,'+','.join(extras)+' from entities join dates on date>=prediction_date-interval 7 day and date<prediction_date group by user_id,prediction_date')
    c.execute('create or replace table concentration as select user_id,prediction_date,max(n)/sum(n) category_concentration from (select user_id,prediction_date,cat_id,sum(n) n from entities join dates on date>=prediction_date-interval 7 day and date<prediction_date where cat_id is not null group by all) group by user_id,prediction_date')
    FEATURES['category_concentration']='已知无冲突品类中最多记录品类的记录占比；无已知品类为空'
    ratios=[]
    for numerator,denominator,name in [('like_7d','click_7d','like_click_ratio'),('cart_7d','click_7d','cart_click_ratio'),('order_7d','click_7d','order_click_ratio'),('order_7d','cart_7d','order_cart_ratio'),('click_1d+like_1d+cart_1d+order_1d','click_7d+like_7d+cart_7d+order_7d','recent_1d_share'),('click_3d+like_3d+cart_3d+order_3d','click_7d+like_7d+cart_7d+order_7d','recent_3d_share'),('records_7d-goods_7d','records_7d','repeat_interaction_share')]:ratios.append(expression(f'({numerator})/nullif(({denominator}),0)',name,f'({numerator})/({denominator})；零分母为空，行为比不是转化概率'))
    c.execute('create or replace table features as select b.*,i.* exclude(user_id,prediction_date),category_concentration,'+','.join(ratios)+',coalesce(d."order">0,false)::int label from base b join interests i using(user_id,prediction_date) left join concentration using(user_id,prediction_date) left join daily d on b.user_id=d.user_id and b.prediction_date=d.date')
def clustering_features(c,as_of):
    """Separate historical snapshot, no label or identifier in model matrix."""
    build(c,as_of,as_of)
    return c.execute('select user_id,'+','.join(FEATURES)+' from features').fetchdf()
