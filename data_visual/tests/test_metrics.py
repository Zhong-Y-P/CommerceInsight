from src.metrics import core
import duckdb

def test_zero_denominator():
    c=duckdb.connect();c.execute('create table events(user_id varchar, goods_id varchar,is_clk int,is_like int,is_addcart int,is_order int)');c.execute("insert into events values ('u','g',0,0,0,1),('u','g',0,0,0,1)")
    d=core(c).iloc[0];assert d.active_users==1;assert d.orders==2;assert d.buyers==1;assert d.buyer_share==1

def test_empty():
    c=duckdb.connect();c.execute('create table events(user_id varchar, goods_id varchar,is_clk int,is_like int,is_addcart int,is_order int)');assert core(c).iloc[0].active_users==0
