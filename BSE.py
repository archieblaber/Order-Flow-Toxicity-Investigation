# -*- coding: utf-8 -*-
#
# BSE: The Bristol Stock Exchange
#
# Version 1.91: November 2024 fixed PT1 + PT2 parameter passing/unpacking
# Version 1.9: March 2024 added PT1+PT2, plus all the docstrings.
# Version 1.8; March 2023 added ZIPSH
# Version 1.7; September 2022 added PRDE
# Version 1.6; September 2021 added PRSH
# Version 1.5; 02 Jan 2021 -- was meant to be the final version before switch to BSE2.x, but that didn't happen :-)
# Version 1.4; 26 Oct 2020 -- change to Python 3.x
# Version 1.3; July 21st, 2018 (Python 2.x)
# Version 1.2; November 17th, 2012 (Python 2.x)
#
# Copyright (c) 2012-2024, Dave Cliff
#
#
# ------------------------
#
# MIT Open-Source License:
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
# associated documentation files (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial
# portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
# LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
# IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
# WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#
# ------------------------
#
#
#
# BSE is a very simple simulation of automated execution traders
# operating on a very simple model of a limit order book (LOB) exchange's matching engine.
#
# major simplifications in this version:
#       (a) only one financial instrument being traded
#       (b) traders can only trade contracts of size 1
#       (c) each trader can have max of one order per single orderbook.
#       (d) traders can replace/overwrite earlier orders, and/or can cancel, with no fee/penalty imposed for doing so
#       (d) simply processes each order in sequence and republishes LOB to all traders
#           => no issues with exchange processing latency/delays or simultaneously issued orders.
#
# NB this code has been written to be readable/intelligible, not efficient!

import sys
import math
import random
import time as chrono

# a bunch of system constants (globals)
bse_sys_minprice = 1                    # minimum price in the system, in cents/pennies
bse_sys_maxprice = 500                  # maximum price in the system, in cents/pennies
# ticksize should be a param of an exchange (so different exchanges can have different ticksizes)
ticksize = 1  # minimum change in price, in cents/pennies


def clamp_price(price):
    return int(max(bse_sys_minprice, min(bse_sys_maxprice, round(price))))


def midpoint_from_lob(lob):
    best_bid = lob['bids']['best']
    best_ask = lob['asks']['best']

    if best_bid is not None and best_ask is not None:
        return 0.5 * (best_bid + best_ask)
    if best_bid is not None:
        return float(best_bid)
    if best_ask is not None:
        return float(best_ask)
    return None


def rolling_mean(values):
    if len(values) < 1:
        return 0.0
    return sum(values) / float(len(values))


def rolling_variance(values):
    if len(values) < 2:
        return 0.0
    mean = rolling_mean(values)
    return sum((value - mean) ** 2 for value in values) / float(len(values))


def serialise_q_table(q_table):
    serialisable = []
    for state in sorted(q_table.keys()):
        serialisable.append({'state': list(state), 'actions': {action: float(value) for action, value in q_table[state].items()}})
    return serialisable


def deserialise_q_table(serialised_entries):
    q_table = {}
    if serialised_entries is None:
        return q_table

    for entry in serialised_entries:
        state = tuple(entry['state'])
        q_table[state] = {action: float(value) for action, value in entry['actions'].items()}
    return q_table


def infer_trade_side(trader_id, trade, order):
    if trade['party2'] == trader_id:
        return order.otype
    if trade['party1'] == trader_id:
        return 'Ask' if order.otype == 'Bid' else 'Bid'
    sys.exit('FAIL: trader not present in infer_trade_side()')


class SessionState:
    def __init__(self, starttime, endtime, params=None):
        params = params or {}

        self.starttime = starttime
        self.endtime = endtime
        self.duration = max(1.0, float(endtime - starttime))

        self.base_fundamental = float(params.get('base_fundamental', 100.0))
        self.markout_horizon = float(params.get('markout_horizon', 30.0))
        self.midprice_window = int(params.get('midprice_window', 50))
        self.ofi_window = int(params.get('ofi_window', 40))
        self.toxicity_window = int(params.get('toxicity_window', 30))
        self.public_price_fallback = params.get('public_price_fallback', 'last_public')
        self.public_price_anchor = float(params.get('public_price_anchor', self.base_fundamental))

        raw_events = params.get('fundamental_jumps', [])
        self.fundamental_events = []
        for event in raw_events:
            event_time = float(event.get('time', starttime))
            if 0.0 <= event_time <= 1.0:
                event_time = starttime + (event_time * self.duration)
            self.fundamental_events.append({'time': event_time, 'delta': float(event.get('delta', 0.0))})
        self.fundamental_events = sorted(self.fundamental_events, key=lambda item: item['time'])

        self.time = starttime
        self.best_bid = None
        self.best_ask = None
        self.midprice = None
        self.public_price = self.base_fundamental
        self.last_trade_price = None
        self.last_trade_time = None
        self.spread_sum = 0.0
        self.spread_observations = 0

        self.midprice_series = []
        self.trade_price_series = []
        self.ofi_series = []
        self.matured_markouts = []
        self.pending_markouts = []
        self.mm_fill_markouts = {}

    def true_value_at(self, time):
        value = self.base_fundamental
        for event in self.fundamental_events:
            if time >= event['time']:
                value += event['delta']
            else:
                break
        return value

    def time_remaining_ratio(self, time):
        return max(0.0, min(1.0, (self.endtime - time) / self.duration))

    def update_public_state(self, time, lob):
        self.time = time
        self.best_bid = lob['bids']['best']
        self.best_ask = lob['asks']['best']
        if self.best_bid is not None and self.best_ask is not None:
            self.spread_sum += float(self.best_ask - self.best_bid)
            self.spread_observations += 1

        midpoint = midpoint_from_lob(lob)
        if midpoint is not None:
            self.midprice = midpoint
            self.public_price = midpoint
            self.midprice_series.append((time, midpoint))
            self.midprice_series = self.midprice_series[-self.midprice_window:]
        elif self.last_trade_price is not None:
            self.public_price = float(self.last_trade_price)
        else:
            if self.public_price_fallback == 'anchor':
                self.public_price = self.public_price_anchor
            elif self.public_price_fallback == 'last_public' and self.public_price is not None:
                self.public_price = float(self.public_price)
            else:
                self.public_price = self.true_value_at(time)

        self._mature_pending_markouts(time)

    def _mature_pending_markouts(self, time):
        if self.public_price is None:
            return

        remaining = []
        for pending in self.pending_markouts:
            if time >= pending['maturity_time']:
                markout = pending['sign'] * (self.public_price - pending['trade_price'])
                self.matured_markouts.append(markout)
                self.matured_markouts = self.matured_markouts[-self.toxicity_window:]

                logical_id = pending.get('logical_id')
                if logical_id is not None:
                    self.mm_fill_markouts.setdefault(logical_id, []).append(markout)
                    self.mm_fill_markouts[logical_id] = self.mm_fill_markouts[logical_id][-self.toxicity_window:]
            else:
                remaining.append(pending)
        self.pending_markouts = remaining

    def record_trade(self, trade, incoming_order):
        self.last_trade_price = float(trade['price'])
        self.last_trade_time = trade['time']
        self.trade_price_series.append((trade['time'], float(trade['price'])))
        self.trade_price_series = self.trade_price_series[-self.midprice_window:]

        sign = 1 if incoming_order.otype == 'Bid' else -1
        self.ofi_series.append(sign)
        self.ofi_series = self.ofi_series[-self.ofi_window:]

        self.pending_markouts.append({'maturity_time': trade['time'] + self.markout_horizon, 'sign': sign, 'trade_price': float(trade['price']), 'logical_id': None})

    def record_market_maker_fill(self, logical_id, side, trade_price, trade_time):
        aggressor_sign = -1 if side == 'Bid' else 1
        self.pending_markouts.append({'maturity_time': trade_time + self.markout_horizon, 'sign': aggressor_sign, 'trade_price': float(trade_price), 'logical_id': logical_id})

    def order_flow_imbalance(self):
        return rolling_mean(self.ofi_series)

    def realised_volatility(self):
        if len(self.midprice_series) < 2:
            return 0.0
        returns = [self.midprice_series[i][1] - self.midprice_series[i - 1][1] for i in range(1, len(self.midprice_series))]
        return math.sqrt(rolling_variance(returns))

    def alpha_signal(self):
        if len(self.midprice_series) < 2:
            return 0.0
        earliest = self.midprice_series[0][1]
        latest = self.midprice_series[-1][1]
        return latest - earliest

    def toxicity_signal(self):
        if len(self.matured_markouts) < 1:
            return 0.0
        toxic = [max(0.0, markout) for markout in self.matured_markouts]
        return rolling_mean(toxic)

    def mean_spread(self):
        if self.spread_observations < 1:
            return None
        return self.spread_sum / float(self.spread_observations)

    def private_signal(self, time, signal_correctness, signal_lead_time):
        public_price = self.public_price
        future_time = min(self.endtime, time + signal_lead_time)
        future_true_value = self.true_value_at(future_time)
        move = future_true_value - public_price
        if abs(move) < ticksize:
            return public_price
        direction = 1 if move > 0 else -1
        if random.random() > signal_correctness:
            direction *= -1
        magnitude = max(abs(move), float(ticksize))
        return public_price + (direction * magnitude)


# an Order/quote has a trader id, a type (buy/sell) price, quantity, timestamp, and unique i.d.
class Order:
    """
    An Order: this is used both for client-orders from exogenous customers to the robot traders acting as sales traders,
    and for the trader-orders (aka quotes) sent by the robot traders to the BSE exchange.
    In both use-cases, an order has a trader-i.d., a type (buy/sell), price, quantity, timestamp, and unique quote-i.d.
    """

    def __init__(self, tid, otype, price, qty, time, qid):
        self.tid = tid  # trader i.d.
        self.otype = otype  # order type
        self.price = price  # price
        self.qty = qty  # quantity
        self.time = time  # timestamp
        self.qid = qid  # quote i.d. (unique to each quote)

    def __str__(self):
        return '[%s %s P=%03d Q=%s T=%5.2f QID:%d]' % \
               (self.tid, self.otype, self.price, self.qty, self.time, self.qid)


class OrderbookHalf:
    """
    OrderbookHalf is one side of the book: a list of bids or a list of asks, each sorted best-price-first,
    and with orders at the same price arranged by arrival time (oldest first) for time-priority processing.
    """

    def __init__(self, booktype, worstprice):
        """
        Create one side of the LOB
        :param booktype: specifies bid or ask side of the LOB.
        :param worstprice: the initial value of the worst price currently showing on the LOB.
        """
        # booktype: bids or asks?
        self.booktype = booktype
        # dictionary of orders received, indexed by Trader ID
        self.orders = {}
        # limit order book, dictionary indexed by price, with order info
        self.lob = {}
        # anonymized LOB, lists, with only price/qty info
        self.lob_anon = []
        # summary stats
        self.best_price = None
        self.best_tid = None
        self.worstprice = worstprice
        self.session_extreme = None    # most extreme price quoted in this session
        self.n_orders = 0  # how many orders?
        self.lob_depth = 0  # how many different prices on lob?

    def anonymize_lob(self):
        """
        anonymize a lob, strip out order details, format as a sorted list
        NB for asks, the sorting should be reversed
        :return: <nothing>
        """
        self.lob_anon = []
        for price in sorted(self.lob):
            qty = self.lob[price][0]
            self.lob_anon.append([price, qty])

    def build_lob(self):
        """
        Take a list of orders and build a limit-order-book (lob) from it
        NB the exchange needs to know arrival times and trader-id associated with each order
        also builds anonymized version (just price/quantity, sorted, as a list) for publishing to traders
        :return: lob as a dictionary (i.e., unsorted)
        """
        lob_verbose = False
        self.lob = {}
        for tid in self.orders:
            order = self.orders.get(tid)
            price = order.price
            if price in self.lob:
                # update existing entry
                qty = self.lob[price][0]
                orderlist = self.lob[price][1]
                orderlist.append([order.time, order.qty, order.tid, order.qid])
                self.lob[price] = [qty + order.qty, orderlist]
            else:
                # create a new dictionary entry
                self.lob[price] = [order.qty, [[order.time, order.qty, order.tid, order.qid]]]
        # create anonymized version
        self.anonymize_lob()
        # record best price and associated trader-id
        if len(self.lob) > 0:
            if self.booktype == 'Bid':
                self.best_price = self.lob_anon[-1][0]
            else:
                self.best_price = self.lob_anon[0][0]
            self.best_tid = self.lob[self.best_price][1][0][2]
        else:
            self.best_price = None
            self.best_tid = None

        if lob_verbose:
            print(self.lob)

    def book_add(self, order):
        """
        Add order to the dictionary holding the list of orders for one side of the LOB.
        Either overwrites old order from this trader
            or dynamically creates new entry in the dictionary
            so there is a max of one order per trader per list
        checks whether length or order list has changed, to distinguish addition/overwrite
        :param order: the order to be added to the book
        :return: character-string indicating whether order-book was added to or overwritten.
        """

        # if this is an ask, does the price set a new extreme-high record?
        if (self.booktype == 'Ask') and ((self.session_extreme is None) or (order.price > self.session_extreme)):
            self.session_extreme = int(order.price)

        # add the order to the book
        n_orders = self.n_orders
        self.orders[order.tid] = order
        self.n_orders = len(self.orders)
        self.build_lob()
        # print('book_add < %s %s' % (order, self.orders))
        if n_orders != self.n_orders:
            return 'Addition'
        else:
            return 'Overwrite'

    def book_del(self, order):
        """
        Delete order from the dictionary holding the orders for one half of the book.
        Assumes max of one order per trader per list.
        Checks that the Trader ID does actually exist in the dict before deletion.
        :param order: the order to be deleted.
        :return: <nothing>
        """
        if self.orders.get(order.tid) is not None:
            del (self.orders[order.tid])
            self.n_orders = len(self.orders)
            self.build_lob()
        # print('book_del %s', self.orders)

    def delete_best(self):
        """
        When the best bid/ask has been hit/lifted, delete it from the book.
        :return: TraderID of the deleted order is return-value, as counterparty to the trade.
        """

        best_price_orders = self.lob[self.best_price]
        best_price_qty = best_price_orders[0]
        best_price_counterparty = best_price_orders[1][0][2]
        if best_price_qty == 1:
            # here the order deletes the best price
            del (self.lob[self.best_price])
            del (self.orders[best_price_counterparty])
            self.n_orders = self.n_orders - 1
            if self.n_orders > 0:
                if self.booktype == 'Bid':
                    self.best_price = max(self.lob.keys())
                else:
                    self.best_price = min(self.lob.keys())
                self.lob_depth = len(self.lob.keys())
            else:
                self.best_price = self.worstprice
                self.lob_depth = 0
        else:
            # best_bid_qty>1 so the order decrements the quantity of the best bid
            # update the lob with the decremented order data
            self.lob[self.best_price] = [best_price_qty - 1, best_price_orders[1][1:]]

            # update the bid list: counterparty's bid has been deleted
            del (self.orders[best_price_counterparty])
            self.n_orders = self.n_orders - 1
        self.build_lob()
        return best_price_counterparty


class Orderbook(OrderbookHalf):
    """ Orderbook for a single tradeable asset: list of bids and list of asks """

    def __init__(self):
        """Construct a new orderbook"""

        self.bids = OrderbookHalf('Bid', bse_sys_minprice)
        self.asks = OrderbookHalf('Ask', bse_sys_maxprice)
        self.tape = []
        self.tape_length = 10000    # max events on in-memory tape (older events can be written to tape_dump file)
        self.quote_id = 0           # unique ID code for each quote accepted onto the book
        self.lob_string = ''        # character-string linearization of public lob items with nonzero quantities


class Exchange(Orderbook):
    """  Exchange's matching engine and limit order book"""

    def add_order(self, order, vrbs):
        """
        add an order to the exchange -- either match with a counterparty order on LOB, or add to LOB.
        :param order: the order to be added to the LOB
        :param vrbs: verbosity: if True, print a running commentary; if False, stay silent.
        :return: [order.qid, response] -- order.qid is the order's unique quote i.d., response is 'Overwrite'|'Addition'
        """
        # add a quote/order to the exchange and update all internal records; return unique i.d.
        order.qid = self.quote_id
        self.quote_id = order.qid + 1
        if vrbs:
            print('add_order QID=%d self.quote.id=%d' % (order.qid, self.quote_id))
        if order.otype == 'Bid':
            response = self.bids.book_add(order)
            best_price = self.bids.lob_anon[-1][0]
            self.bids.best_price = best_price
            self.bids.best_tid = self.bids.lob[best_price][1][0][2]
        else:
            response = self.asks.book_add(order)
            best_price = self.asks.lob_anon[0][0]
            self.asks.best_price = best_price
            self.asks.best_tid = self.asks.lob[best_price][1][0][2]
        return [order.qid, response]

    def del_order(self, time, order, tape_file, vrbs):
        """
        Delete an order from the exchange.
        :param time: the current time.
        :param order: the order to be deleted from the LOB.
        :param tape_file: if not None, write details of the cancellation to the tape file.
        :param vrbs: verbosity: if True, print a running commentary; if False, stay silent.
        :return: <nothing>
        """
        # delete a trader's quote/order from the exchange, update all internal records
        if vrbs:
            print('del_order QID=%d' % order.qid)
        if order.otype == 'Bid':
            self.bids.book_del(order)
            if self.bids.n_orders > 0:
                best_price = self.bids.lob_anon[-1][0]
                self.bids.best_price = best_price
                self.bids.best_tid = self.bids.lob[best_price][1][0][2]
            else:  # this side of book is empty
                self.bids.best_price = None
                self.bids.best_tid = None
            cancel_record = {'type': 'Cancel', 'time': time, 'order': order}
            if tape_file is not None:
                tape_file.write('CAN, %f, %d, Bid, %d\n' % (time, order.qid, order.price))
            self.tape.append(cancel_record)
            # right-truncate the tape so that it keeps only the most recent items
            self.tape = self.tape[-self.tape_length:]

        elif order.otype == 'Ask':
            self.asks.book_del(order)
            if self.asks.n_orders > 0:
                best_price = self.asks.lob_anon[0][0]
                self.asks.best_price = best_price
                self.asks.best_tid = self.asks.lob[best_price][1][0][2]
            else:  # this side of book is empty
                self.asks.best_price = None
                self.asks.best_tid = None
            
            cancel_record = {'type': 'Cancel', 'time': time, 'order': order}
            if tape_file is not None:
                tape_file.write('CAN, %f, %d, Ask, %d\n' % (time, order.qid, order.price))
            self.tape.append(cancel_record)
            # right-truncate the tape so that it keeps only the most recent items
            self.tape = self.tape[-self.tape_length:]
        else:
            # neither bid nor ask?
            sys.exit('bad order type in del_quote()')

    def process_order(self, time, order, tape_file, vrbs):
        """
        Process an order from a trader -- this is the BSE Matching Engine.
        :param time: the current time.
        :param order: the order to be processed.
        :param tape_file: if is not None then write details of transaction to tape_file
        :param vrbs: verbosity: if True, print a running commentary; if False, stay silent.
        :return: transaction_record if the order results in a transaction, otherwise None.
        """
        # receive an order and either add it to the relevant LOB (ie treat as limit order)
        # or if it crosses the best counterparty offer, execute it (treat as a market order)
        oprice = order.price
        counterparty = None
        price = None
        [qid, response] = self.add_order(order, vrbs)  # add it to the order lists -- overwriting any previous order
        order.qid = qid
        if vrbs:
            print('QUID: order.quid=%d' % order.qid)
            print('RESPONSE: %s' % response)
        best_ask = self.asks.best_price
        best_ask_tid = self.asks.best_tid
        best_bid = self.bids.best_price
        best_bid_tid = self.bids.best_tid
        if order.otype == 'Bid':
            if self.asks.n_orders > 0 and best_bid >= best_ask:
                # bid lifts the best ask
                if vrbs:
                    print("Bid $%s lifts best ask" % oprice)
                counterparty = best_ask_tid
                price = best_ask  # bid crossed ask, so use ask price
                if vrbs:
                    print('counterparty, price', counterparty, price)
                # delete the ask just crossed
                self.asks.delete_best()
                # delete the bid that was the latest order
                self.bids.delete_best()
        elif order.otype == 'Ask':
            if self.bids.n_orders > 0 and best_ask <= best_bid:
                # ask hits the best bid
                if vrbs:
                    print("Ask $%s hits best bid" % oprice)
                # remove the best bid
                counterparty = best_bid_tid
                price = best_bid  # ask crossed bid, so use bid price
                if vrbs:
                    print('counterparty, price', counterparty, price)
                # delete the bid just crossed, from the exchange's records
                self.bids.delete_best()
                # delete the ask that was the latest order, from the exchange's records
                self.asks.delete_best()
        else:
            # we should never get here
            sys.exit('process_order() given neither Bid nor Ask')
        # NB at this point we have deleted the order from the exchange's records
        # but the two traders concerned still have to be notified
        if vrbs:
            print('counterparty %s' % counterparty)
        if counterparty is not None:
            # process the trade
            if vrbs:
                print('>>>>>>>>>>>>>>>>>TRADE t=%010.3f $%d %s %s' % (time, price, counterparty, order.tid))
            transaction_record = {'type': 'Trade',
                                  'time': time,
                                  'price': price,
                                  'party1': counterparty,
                                  'party2': order.tid,
                                  'qty': order.qty
                                  }
            if tape_file is not None:
                tape_file.write('TRD, %f, %d\n' % (time, price))
            self.tape.append(transaction_record)
            # right-truncate the tape so that it keeps only the most recent items
            self.tape = self.tape[-self.tape_length:]

            return transaction_record
        else:
            return None

    def tape_dump(self, fname, fmode, tmode):
        """
        Currently tape_dump only writes a list of transactions (i.e., it ignores any cancellations)
        :param fname: filename to write to.
        :param fmode: file-open write/append mode.
        :param tmode: if set to 'wipe', wipes the tape clean after writing it to file.
        :return:
        """
        dumpfile = open(fname, fmode)
        dumpfile.write('Event Type, Time, Price\n')
        for tapeitem in self.tape:
            if tapeitem['type'] == 'Trade':
                dumpfile.write('Trd, %010.3f, %s\n' % (tapeitem['time'], tapeitem['price']))
        dumpfile.close()
        if tmode == 'wipe':
            self.tape = []

    def publish_lob(self, time, lob_file, vrbs):
        """
        Returns the public LOB data published by the exchange, 
        i.e. the version of the LOB that's accessible to the traders.
        :param time: the current time.
        :param lob_file: 
        :param vrbs: verbosity: if True, print a running commentary; if False, stay silent.
        :return: the public LOB data.
        """
        public_data = dict()
        public_data['time'] = time
        public_data['bids'] = {'best': self.bids.best_price,
                               'worst': self.bids.worstprice,
                               'n': self.bids.n_orders,
                               'lob': self.bids.lob_anon}
        public_data['asks'] = {'best': self.asks.best_price,
                               'worst': self.asks.worstprice,
                               'sess_hi': self.asks.session_extreme,
                               'n': self.asks.n_orders,
                               'lob': self.asks.lob_anon}
        public_data['QID'] = self.quote_id
        public_data['tape'] = self.tape

        if lob_file is not None:
            # build a linear character-string summary of only those prices on LOB with nonzero quantities
            lobstring = 'Bid:,'
            n_bids = len(self.bids.lob_anon)
            if n_bids > 0:
                lobstring += '%d,' % n_bids
                for lobitem in self.bids.lob_anon:
                    price_str = '%d,' % lobitem[0]
                    qty_str = '%d,' % lobitem[1]
                    lobstring = lobstring + price_str + qty_str
            else:
                lobstring += '0,'
            lobstring += 'Ask:,'
            n_asks = len(self.asks.lob_anon)
            if n_asks > 0:
                lobstring += '%d,' % n_asks
                for lobitem in self.asks.lob_anon:
                    price_str = '%d,' % lobitem[0]
                    qty_str = '%d,' % lobitem[1]
                    lobstring = lobstring + price_str + qty_str
            else:
                lobstring += '0,'
            # is this different to the last lob_string?
            if lobstring != self.lob_string:
                # write it
                lob_file.write('%.3f, %s\n' % (time, lobstring))
                # remember it
                self.lob_string = lobstring

        if vrbs:
            vstr = 'publish_lob: t=%f' % time
            vstr += ' BID_lob=%s' % public_data['bids']['lob']
            # vstr += 'best=%s; worst=%s; n=%s ' % (self.bids.best_price, self.bids.worstprice, self.bids.n_orders)
            vstr += ' ASK_lob=%s' % public_data['asks']['lob']
            # vstr += 'qid=%d' % self.quote_id
            print(vstr)

        return public_data


# #################--Traders below here--#############


# Trader superclass
# all Traders have a trader id, bank balance, blotter, and list of orders to execute
class Trader:
    """The parent class for all types of robot trader in BSE"""

    def __init__(self, ttype, tid, balance, params, time):
        """
        Initializes a generic trader with attributes common to all/most types of trader
        Some trader types (e.g. ZIP) then have additional specialised initialisation steps
        :param ttype: the trader type
        :param tid: the trader I.D. (a non-negative integer)
        :param balance: how much money it has in the bank when it is created
        :param params: a set of parameter-values, for those trader-types that have parameters
        :param time: the time this trader was created
        """
        self.ttype = ttype          # what type / strategy this trader is
        self.tid = tid              # trader unique ID code
        self.balance = balance      # money in the bank
        self.params = params        # parameters/extras associated with this trader-type or individual trader.
        self.blotter = []           # record of trades executed
        self.blotter_length = 100   # maximum length of blotter
        self.orders = []            # customer orders currently being worked (fixed at len=1 in BSE1.x)
        self.n_quotes = 0           # number of quotes live on LOB
        self.birthtime = time       # used when calculating age of a trader/strategy
        self.profitpertime = 0      # profit per unit time
        self.profit_mintime = 60    # minimum duration in seconds for calculating profitpertime
        self.n_trades = 0           # how many trades has this trader done?
        self.lastquote = None       # record of what its last quote was
        self.session_state = None
        self.cancel_requested = False

    def __str__(self):
        """ return a character-string that summarises a trader """
        return '[TID %s type %s balance %s blotter %s orders %s n_trades %s profitpertime %s]' \
               % (self.tid, self.ttype, self.balance, self.blotter, self.orders, self.n_trades, self.profitpertime)

    def add_order(self, order, vrbs):
        """
        What a trader calls when it receives a new customer order/assignment
        :param order: the customer order/assignment to be added
        :param vrbs: verbosity: if True, print a running commentary; if False, stay silent.
        :return response: string to indicate whether the trader needs to cancel its current order on the LOB
        """
        # in this version, trader has at most one order,
        # if allow more than one, this needs to be self.orders.append(order)
        if self.n_quotes > 0:
            # this trader has a live quote on the LOB, from a previous customer order
            # need response to signal cancellation/withdrawal of that quote
            response = 'LOB_Cancel'
        else:
            response = 'Proceed'
        self.orders = [order]
        if vrbs:
            print('add_order < response=%s' % response)
        return response

    def attach_session_state(self, session_state):
        self.session_state = session_state

    def request_cancel(self):
        self.cancel_requested = True

    def clear_cancel_request(self):
        self.cancel_requested = False

    def del_order(self, order):
        """What a trader calls when it wants to delete an existing customer order/assignment """
        if order is None:
            pass    # this line is purely to stop PyCharm from warning about order being an unused parameter
        # this is lazy: assumes each trader has only one customer order with quantity=1, so deleting sole order
        self.orders = []

    def profitpertime_update(self, time, birthtime, totalprofit):
        """
        Calculates the trader's profit per unit time, but only if it has been alive longer than profit_mintime
        This is to avoid situations where a trader is created and then immediately makes a profit and
        hence the profit per unit time is a sky-high value, because the time_alive divisor is close to zero.
        :param time: the current time.
        :param birthtime: the time when the trader was created.
        :param totalprofit: the trader's current total accumulated profit.
        :return: profit per second.
        """
        time_alive = (time - birthtime)
        if time_alive >= self.profit_mintime:
            profitpertime = totalprofit / time_alive
        else:
            # if it's not been alive long enough, divide it by mintime instead of actual time
            profitpertime = totalprofit / self.profit_mintime
        return profitpertime

    def bookkeep(self, time, trade, order, vrbs):
        """
        Update trader's individual records of transactions, profit/loss etc.
        :param trade: details of the transaction that took place.
        :param order: details of the customer order that led to the transaction.
        :param vrbs: verbosity: if True, print a running commentary; if False, stay silent.
        :param time: the current time.
        :return: <nothing>
        """
        outstr = ""
        for order in self.orders:
            outstr = outstr + str(order)

        self.blotter.append(trade)  # add trade record to trader's blotter
        self.blotter = self.blotter[-self.blotter_length:]  # right-truncate to keep to length

        # NB What follows is **LAZY** -- assumes all orders are quantity=1
        transactionprice = trade['price']
        if self.orders[0].otype == 'Bid':
            profit = self.orders[0].price - transactionprice
        else:
            profit = transactionprice - self.orders[0].price
        self.balance += profit
        self.n_trades += 1
        self.profitpertime = self.balance / (time - self.birthtime)

        if profit < 0:
            print(profit)
            print(trade)
            print(order)
            sys.exit('FAIL: negative profit')

        if vrbs:
            print('%s profit=%d balance=%d profit/time=%s' % (outstr, profit, self.balance, str(self.profitpertime)))
        self.del_order(order)  # delete the order

        if hasattr(self, 'strats') and hasattr(self, 'active_strat'):
            if self.strats is not None:
                self.strats[self.active_strat]['profit'] += profit
                totalprofit = self.strats[self.active_strat]['profit']
                birthtime = self.strats[self.active_strat]['start_t']
                self.strats[self.active_strat]['pps'] = self.profitpertime_update(time, birthtime, totalprofit)

    def respond(self, time, lob, trade, vrbs):
        """
        Specify how a trader responds to events in the market.
        For Trader superclass, this is minimal action, but expect it to be overloaded by specific trading strategies.
        :param time:
        :param lob:
        :param trade:
        :param vrbs: verbosity: if True, print a running commentary; if False, stay silent.
        :return:
        """

        # any trader subclass with custom respond() must include this update of profitpertime
        self.profitpertime = self.profitpertime_update(time, self.birthtime, self.balance)
        return None

    def stats_record(self):
        """
        Return a logical accounting record used by trade_stats().
        """
        return self.ttype, self.tid, self.balance


class TraderZIC(Trader):
    """
    Trader subclass ZI-C: after Gode & Sunder 1993
    """

    def getorder(self, time, countdown, lob):
        """
        Create this trader's order to be sent to the exchange.
        :param time: the current time.
        :param countdown: how much time before market closes (not used by ZIC).
        :param lob: the current state of the LOB.
        :return: a new order from this trader.
        """
        # this test for negative countdown is purely to stop PyCharm warning about unused parameter value
        if countdown < 0:
            sys.exit('Negative countdown')

        if len(self.orders) < 1:
            # no orders: return NULL
            order = None
        else:
            minprice = lob['bids']['worst']
            maxprice = lob['asks']['worst']
            qid = lob['QID']
            limit = self.orders[0].price
            otype = self.orders[0].otype
            if otype == 'Bid':
                quoteprice = random.randint(int(minprice), int(limit))
            else:
                quoteprice = random.randint(int(limit), int(maxprice))
                # NB should check it == 'Ask' and barf if not
            order = Order(self.tid, otype, quoteprice, self.orders[0].qty, time, qid)
            self.lastquote = order
        return order


class TraderShaver(Trader):
    """
    Trader subclass Shaver: shaves a penny off the best price;
    but if there is no best price, creates "stub quote" at system max/min
    """

    def getorder(self, time, countdown, lob):
        """
        Create this trader's order to be sent to the exchange.
        :param time: the current time.
        :param countdown: how much time before market close (not used by SHVR).
        :param lob: the current state of the LOB.
        :return: a new order from this trader.
        """
        # this test for negative countdown is purely to stop PyCharm warning about unused parameter value
        if countdown < 0:
            sys.exit('Negative countdown')

        if len(self.orders) < 1:
            order = None
        else:
            limitprice = self.orders[0].price
            otype = self.orders[0].otype
            if otype == 'Bid':
                if lob['bids']['n'] > 0:
                    quoteprice = lob['bids']['best'] + 1
                    if quoteprice > limitprice:
                        quoteprice = limitprice
                else:
                    quoteprice = lob['bids']['worst']
            else:
                if lob['asks']['n'] > 0:
                    quoteprice = lob['asks']['best'] - 1
                    if quoteprice < limitprice:
                        quoteprice = limitprice
                else:
                    quoteprice = lob['asks']['worst']
            order = Order(self.tid, otype, quoteprice, self.orders[0].qty, time, lob['QID'])
            self.lastquote = order
        return order
    
class TraderINF(Trader):
    def __init__(self, ttype, tid, balance, params, time):
        Trader.__init__(self, ttype, tid, balance, params, time)
        params = params if type(params) is dict else {}

        self.signal_correctness = float(params.get('signal_correctness', 0.90))
        self.signal_lead_time = float(params.get('signal_lead_time', 240.0))
        self.edge_threshold = float(params.get('edge_threshold', 0.5))
        self.take_threshold = float(params.get('take_threshold', self.edge_threshold))
        self.participation_rate = float(params.get('participation_rate', 1.0))
        self.max_position = int(params.get('max_position', 16))
        self.trade_size = int(params.get('trade_size', 2))
        self.fallback_reference_price = float(params.get('fallback_reference_price', 100.0))

        self.cash = balance
        self.inventory = 0
        self.last_estimate = None

    def mark_to_market_wealth(self):
        reference_price = self.fallback_reference_price
        if self.session_state is not None and self.session_state.public_price is not None:
            reference_price = self.session_state.public_price
        return self.cash + (self.inventory * reference_price)

    def getorder(self, time, countdown, lob):
        if countdown < 0:
            sys.exit('Negative countdown')
        if self.session_state is None:
            return None

        public_price = self.session_state.public_price
        if public_price is None:
            return None

        estimate = self.session_state.private_signal(time, self.signal_correctness, self.signal_lead_time)
        self.last_estimate = estimate
        edge = estimate - public_price

        if abs(edge) < self.edge_threshold or random.random() > self.participation_rate:
            self.request_cancel()
            return None

        best_bid = lob['bids']['best']
        best_ask = lob['asks']['best']
        order = None

        if edge > 0 and self.inventory < self.max_position:
            if best_ask is not None and (estimate - best_ask) >= self.take_threshold:
                order = Order(self.tid, 'Bid', best_ask, self.trade_size, time, lob['QID'])
        elif edge < 0 and self.inventory > -self.max_position:
            if best_bid is not None and (best_bid - estimate) >= self.take_threshold:
                order = Order(self.tid, 'Ask', best_bid, self.trade_size, time, lob['QID'])

        if order is None:
            self.request_cancel()
            return None

        self.clear_cancel_request()
        self.lastquote = order
        return order

    def bookkeep(self, time, trade, order, vrbs):
        side = infer_trade_side(self.tid, trade, order)
        transactionprice = trade['price']

        if side == 'Bid':
            self.cash -= transactionprice
            self.inventory += trade['qty']
        else:
            self.cash += transactionprice
            self.inventory -= trade['qty']

        self.balance = self.mark_to_market_wealth()
        self.n_trades += 1
        self.profitpertime = self.profitpertime_update(time, self.birthtime, self.balance)
        self.blotter.append(trade)
        self.blotter = self.blotter[-self.blotter_length:]
        self.n_quotes = 0
        self.lastquote = None

        if vrbs:
            print('%s proprietary INF balance=%s inventory=%s' % (self.tid, self.balance, self.inventory))

    def respond(self, time, lob, trade, vrbs):
        if lob is not None and self.session_state is not None:
            self.session_state.update_public_state(time, lob)
        self.balance = self.mark_to_market_wealth()
        return Trader.respond(self, time, lob, trade, vrbs)


class MarketMakerCore:
    def __init__(self, ttype, logical_id, balance, params, time):
        self.ttype = ttype
        self.logical_id = logical_id
        params = params if type(params) is dict else {}

        self.base_spread = float(params.get('base_spread', 6.0))
        self.inventory_limit = int(params.get('inventory_limit', 8))
        self.inventory_skew = float(params.get('inventory_skew', 1.0))
        self.inventory_spread_weight = float(params.get('inventory_spread_weight', 0.75))
        self.alpha_weight = float(params.get('alpha_weight', 0.35))
        self.volatility_weight = float(params.get('volatility_weight', 1.25))
        self.toxicity_weight = float(params.get('toxicity_weight', 1.75))
        self.one_sided_inventory_frac = float(params.get('one_sided_inventory_frac', 0.75))
        self.toxicity_withdraw_threshold = float(params.get('toxicity_withdraw_threshold', 2.0))
        self.quote_qty = int(params.get('quote_qty', 1))
        self.quote_refresh_interval = float(params.get('quote_refresh_interval', 0.0))
        self.skew_ticks = float(params.get('skew_ticks', 2.0))
        self.fallback_reference_price = float(params.get('fallback_reference_price', 100.0))

        self.cash = balance
        self.inventory = 0
        self.balance = balance
        self.last_wealth = balance
        self.birthtime = time
        self.session_state = None

        self.recent_pnl = []
        self.inventory_path = [0]
        self.wealth_path = [balance]
        self.quote_spreads = []
        self.realised_spreads = []
        self.quote_count = 0
        self.fill_count = 0
        self.max_drawdown = 0.0
        self.drawdown_peak = balance

        self.policy_centre_shift = 0.0
        self.policy_spread_adjustment = 0.0
        self.side_enabled = {'Bid': True, 'Ask': True}

    def attach_session_state(self, session_state):
        self.session_state = session_state

    def public_reference_price(self):
        if self.session_state is not None and self.session_state.public_price is not None:
            return float(self.session_state.public_price)
        return self.fallback_reference_price

    def mark_to_market_wealth(self):
        return self.cash + (self.inventory * self.public_reference_price())

    def current_inventory_pressure(self):
        return self.inventory / float(max(1, self.inventory_limit))

    def reserve_price(self):
        public_price = self.public_reference_price()
        alpha = 0.0
        if self.session_state is not None:
            alpha = self.session_state.alpha_signal()
        inventory_term = self.inventory_skew * self.inventory
        return public_price + (self.alpha_weight * alpha) - inventory_term + self.policy_centre_shift

    def quote_width(self):
        volatility = 0.0
        toxicity = 0.0
        if self.session_state is not None:
            volatility = self.session_state.realised_volatility()
            toxicity = self.session_state.toxicity_signal()
        width = self.base_spread
        width += self.volatility_weight * volatility
        width += self.toxicity_weight * toxicity
        width += self.inventory_spread_weight * abs(self.inventory)
        width += self.policy_spread_adjustment
        return max(2.0, width)

    def reset_policy(self):
        self.policy_centre_shift = 0.0
        self.policy_spread_adjustment = 0.0
        self.side_enabled = {'Bid': True, 'Ask': True}

    def prepare_policy(self, time, lob):
        self.reset_policy()

        toxicity = 0.0
        imbalance = 0.0
        if self.session_state is not None:
            toxicity = self.session_state.toxicity_signal()
            imbalance = self.session_state.order_flow_imbalance()

        inventory_pressure = self.current_inventory_pressure()

        if self.inventory >= self.inventory_limit:
            self.side_enabled['Bid'] = False
        if self.inventory <= -self.inventory_limit:
            self.side_enabled['Ask'] = False

        if inventory_pressure >= self.one_sided_inventory_frac:
            self.side_enabled['Bid'] = False
        elif inventory_pressure <= -self.one_sided_inventory_frac:
            self.side_enabled['Ask'] = False

        if toxicity >= self.toxicity_withdraw_threshold:
            if imbalance > 0.0:
                self.side_enabled['Ask'] = False
            elif imbalance < 0.0:
                self.side_enabled['Bid'] = False

    def build_quote(self, side, time, lob):
        self.prepare_policy(time, lob)

        if not self.side_enabled.get(side, True):
            return None

        width = self.quote_width()
        half_spread = max(1.0, width / 2.0)
        centre = self.reserve_price()

        if side == 'Bid':
            quoteprice = centre - half_spread
            best_bid = lob['bids']['best']
            best_ask = lob['asks']['best']
            if best_bid is not None:
                quoteprice = min(quoteprice, best_bid + ticksize)
            if best_ask is not None:
                quoteprice = min(quoteprice, best_ask - ticksize)
        else:
            quoteprice = centre + half_spread
            best_bid = lob['bids']['best']
            best_ask = lob['asks']['best']
            if best_ask is not None:
                quoteprice = max(quoteprice, best_ask - ticksize)
            if best_bid is not None:
                quoteprice = max(quoteprice, best_bid + ticksize)

        if best_bid is not None and best_ask is not None and best_ask - best_bid <= ticksize:
            return None

        quoteprice = clamp_price(quoteprice)
        self.quote_spreads.append(width)
        self.quote_spreads = self.quote_spreads[-200:]
        self.quote_count += 1

        return Order(None, side, quoteprice, self.quote_qty, time, lob['QID'])

    def update_after_trade(self, shell, time, trade, order):
        own_side = infer_trade_side(shell.tid, trade, order)
        transactionprice = trade['price']

        if own_side == 'Bid':
            self.cash -= transactionprice
            self.inventory += trade['qty']
        else:
            self.cash += transactionprice
            self.inventory -= trade['qty']

        wealth = self.mark_to_market_wealth()
        pnl = wealth - self.last_wealth
        self.last_wealth = wealth
        self.balance = wealth

        self.recent_pnl.append(pnl)
        self.recent_pnl = self.recent_pnl[-30:]
        self.inventory_path.append(self.inventory)
        self.inventory_path = self.inventory_path[-500:]
        self.wealth_path.append(wealth)
        self.wealth_path = self.wealth_path[-500:]
        self.drawdown_peak = max(self.drawdown_peak, wealth)
        self.max_drawdown = max(self.max_drawdown, self.drawdown_peak - wealth)

        self.fill_count += 1
        if self.session_state is not None:
            self.session_state.record_market_maker_fill(self.logical_id, own_side, transactionprice, trade['time'])
            public_price = self.session_state.public_price
        else:
            public_price = None

        if public_price is not None:
            if own_side == 'Bid':
                realised_spread = public_price - transactionprice
            else:
                realised_spread = transactionprice - public_price
            self.realised_spreads.append(realised_spread)
            self.realised_spreads = self.realised_spreads[-200:]

        shell.balance = wealth
        shell.n_trades += 1
        shell.profitpertime = shell.profitpertime_update(time, shell.birthtime, shell.balance)
        shell.blotter.append(trade)
        shell.blotter = shell.blotter[-shell.blotter_length:]
        shell.n_quotes = 0
        shell.lastquote = None

        return pnl

    def sync_shell(self, shell, time):
        shell.balance = self.mark_to_market_wealth()
        shell.profitpertime = shell.profitpertime_update(time, shell.birthtime, shell.balance)

    def avg_inventory(self):
        return rolling_mean(self.inventory_path)

    def inventory_variance(self):
        return rolling_variance(self.inventory_path)

    def fill_ratio(self):
        return self.fill_count / float(max(1, self.quote_count))

    def avg_quoted_spread(self):
        return rolling_mean(self.quote_spreads)

    def avg_realised_spread(self):
        return rolling_mean(self.realised_spreads)

    def avg_fill_markout(self):
        if self.session_state is None:
            return 0.0
        return rolling_mean(self.session_state.mm_fill_markouts.get(self.logical_id, []))


class MarketMakerCoreDumb(MarketMakerCore):
    def reserve_price(self):
        return self.public_reference_price()

    def quote_width(self):
        return max(2.0, float(self.base_spread))

    def prepare_policy(self, time, lob):
        self.reset_policy()

        if self.inventory >= self.inventory_limit:
            self.side_enabled['Bid'] = False
        if self.inventory <= -self.inventory_limit:
            self.side_enabled['Ask'] = False


class MarketMakerCoreQ(MarketMakerCore):
    ACTIONS = ['keep', 'tighten', 'widen', 'skew_down', 'skew_up', 'bid_only', 'ask_only']

    def __init__(self, ttype, logical_id, balance, params, time):
        MarketMakerCore.__init__(self, ttype, logical_id, balance, params, time)
        params = params if type(params) is dict else {}

        self.alpha = float(params.get('alpha', 0.15))
        self.gamma = float(params.get('gamma', 0.90))
        self.epsilon = float(params.get('epsilon', 0.05))
        self.inventory_penalty = float(params.get('inventory_penalty', 0.10))
        self.toxicity_penalty = float(params.get('toxicity_penalty', 1.00))
        self.terminal_inventory_penalty = float(params.get('terminal_inventory_penalty', 0.25))
        self.learning_enabled = bool(params.get('learning_enabled', True))
        self.training_label = params.get('training_label', 'online')
        self.q_table = deserialise_q_table(params.get('initial_q_table'))
        self.last_state = None
        self.last_action = None
        self.last_reward = 0.0

    def get_qs(self, state):
        if state not in self.q_table:
            self.q_table[state] = {action: 0.0 for action in MarketMakerCoreQ.ACTIONS}
        return self.q_table[state]

    def bucket_inventory(self):
        if self.inventory <= -2:
            return 'short'
        if self.inventory >= 2:
            return 'long'
        return 'flat'

    def bucket_recent_pnl(self):
        avg_pnl = rolling_mean(self.recent_pnl)
        if avg_pnl < -1.0:
            return 'losing'
        if avg_pnl > 1.0:
            return 'winning'
        return 'neutral'

    def bucket_spread(self):
        width = self.quote_width()
        if width <= self.base_spread + 1.0:
            return 'tight'
        if width >= self.base_spread + 4.0:
            return 'wide'
        return 'normal'

    def bucket_imbalance(self):
        imbalance = 0.0 if self.session_state is None else self.session_state.order_flow_imbalance()
        if imbalance <= -0.25:
            return 'sell'
        if imbalance >= 0.25:
            return 'buy'
        return 'balanced'

    def bucket_alpha(self):
        alpha = 0.0 if self.session_state is None else self.session_state.alpha_signal()
        if alpha <= -1.0:
            return 'down'
        if alpha >= 1.0:
            return 'up'
        return 'flat'

    def bucket_toxicity(self):
        toxicity = 0.0 if self.session_state is None else self.session_state.toxicity_signal()
        if toxicity >= 2.0:
            return 'high'
        if toxicity >= 0.75:
            return 'medium'
        return 'low'

    def bucket_time_remaining(self):
        if self.session_state is None:
            return 'mid'
        ratio = self.session_state.time_remaining_ratio(self.session_state.time)
        if ratio > 0.66:
            return 'open'
        if ratio < 0.20:
            return 'close'
        return 'mid'

    def state(self):
        return (
            self.bucket_inventory(),
            self.bucket_recent_pnl(),
            self.bucket_spread(),
            self.bucket_imbalance(),
            self.bucket_alpha(),
            self.bucket_toxicity(),
            self.bucket_time_remaining()
        )

    def choose_action(self, state):
        if not self.learning_enabled and state not in self.q_table:
            return 'keep'
        if random.random() < self.epsilon:
            return random.choice(MarketMakerCoreQ.ACTIONS)
        qs = self.get_qs(state)
        best_q = max(qs.values())
        best_actions = [action for action in MarketMakerCoreQ.ACTIONS if qs[action] == best_q]
        return random.choice(best_actions)

    def export_policy(self):
        return {'policy_type': 'AMMQ', 'training_label': self.training_label, 'q_table': serialise_q_table(self.q_table), 'epsilon': self.epsilon, 'alpha': self.alpha, 'gamma': self.gamma, 'learning_enabled': self.learning_enabled}

    def prepare_policy(self, time, lob):
        MarketMakerCore.prepare_policy(self, time, lob)

        state = self.state()
        action = self.choose_action(state)
        self.last_state = state
        self.last_action = action

        if action == 'tighten':
            self.policy_spread_adjustment -= 1.0
        elif action == 'widen':
            self.policy_spread_adjustment += 1.0
        elif action == 'skew_down':
            self.policy_centre_shift -= self.skew_ticks
        elif action == 'skew_up':
            self.policy_centre_shift += self.skew_ticks
        elif action == 'bid_only':
            self.side_enabled['Ask'] = False
        elif action == 'ask_only':
            self.side_enabled['Bid'] = False

    def update_after_trade(self, shell, time, trade, order):
        pnl = MarketMakerCore.update_after_trade(self, shell, time, trade, order)

        toxicity = 0.0 if self.session_state is None else self.session_state.toxicity_signal()
        reward = pnl
        reward -= self.inventory_penalty * abs(self.inventory)
        reward -= self.toxicity_penalty * toxicity
        if self.session_state is not None and self.session_state.time_remaining_ratio(time) < 0.05:
            reward -= self.terminal_inventory_penalty * abs(self.inventory)
        self.last_reward = reward

        if self.learning_enabled and self.last_state is not None and self.last_action is not None:
            current_qs = self.get_qs(self.last_state)
            next_state = self.state()
            next_qs = self.get_qs(next_state)
            old_q = current_qs[self.last_action]
            best_next_q = max(next_qs.values())
            current_qs[self.last_action] = old_q + self.alpha * (reward + self.gamma * best_next_q - old_q)

        return pnl


class MarketMakerCoreGA(MarketMakerCore):
    pass


class TraderAMM(Trader):
    def __init__(self, ttype, tid, balance, params, time):
        Trader.__init__(self, ttype, tid, balance, params, time)
        if type(params) is not dict or 'core' not in params or 'quote_side' not in params:
            sys.exit('FAIL: AMM shell initialised without core/quote_side')
        self.core = params['core']
        self.quote_side = params['quote_side']
        self.balance = self.core.mark_to_market_wealth()
        self.last_quote_submit_time = None

    def attach_session_state(self, session_state):
        Trader.attach_session_state(self, session_state)
        self.core.attach_session_state(session_state)

    def getorder(self, time, countdown, lob):
        if self.last_quote_submit_time is not None:
            quote_age = time - self.last_quote_submit_time
            if quote_age < self.core.quote_refresh_interval:
                self.clear_cancel_request()
                return None

        order = self.core.build_quote(self.quote_side, time, lob)
        if order is None:
            if self.lastquote is not None:
                self.request_cancel()
            else:
                self.clear_cancel_request()
            return None
        order.tid = self.tid
        self.clear_cancel_request()
        self.lastquote = order
        self.last_quote_submit_time = time
        return order

    def bookkeep(self, time, trade, order, vrbs):
        self.core.update_after_trade(self, time, trade, order)

    def respond(self, time, lob, trade, vrbs):
        if lob is not None and self.session_state is not None:
            self.session_state.update_public_state(time, lob)
        self.core.sync_shell(self, time)
        return False

    def stats_record(self):
        return self.ttype, self.core.logical_id, self.core.mark_to_market_wealth()



# #########################---Below lies the experiment/test-rig---##################


def trade_stats(expid, traders, dumpfile, time, lob):
    """
    Dump CSV statistics on exchange data and trader population to file for later analysis.
    This makes no assumptions about the number of types of traders, or the number of traders of any one type
    -- allows either/both to change between successive calls, but that does make it inefficient as it has to
    re-analyse the entire set of traders on each call.
    :param expid: the experiment-I.D. character-string.
    :param traders: the list of traders in the market.
    :param dumpfile: the file that will be written to.
    :param time: the current time.
    :param lob: the current state of the LOB.
    :return: <nothing>
    """

    # Analyse the set of traders, to see what types we have
    trader_types = {}
    for trader_id in traders:
        ttype, logical_id, balance = traders[trader_id].stats_record()
        trader_types.setdefault(ttype, {})
        trader_types[ttype][logical_id] = balance

    # first two columns of output are the session_id and the time
    dumpfile.write('%s, %06d, ' % (expid, time))

    # second two columns of output are the LOB best bid and best offer (or 'None' if they're undefined)
    if lob['bids']['best'] is not None:
        dumpfile.write('%d, ' % (lob['bids']['best']))
    else:
        dumpfile.write('None, ')
    if lob['asks']['best'] is not None:
        dumpfile.write('%d, ' % (lob['asks']['best']))
    else:
        dumpfile.write('None, ')

    # total remaining number of columns printed depends on number of different trader-types at this timestep
    # for each trader type we print FOUR columns...
    # TraderTypeCode, TotalProfitForThisTraderType, NumberOfTradersOfThisType, AverageProfitPerTraderOfThisType
    for ttype in sorted(list(trader_types.keys())):
        balances = list(trader_types[ttype].values())
        n = len(balances)
        s = sum(balances)
        dumpfile.write('%s, %d, %d, %f, ' % (ttype, s, n, s / float(n)))

    dumpfile.write('\n')


def collect_session_metrics(sess_id, traders, exchange, session_state):
    mm_metrics = {}
    informed_wealths = []
    informed_inventories = []
    informed_trade_counts = []
    for trader_id in traders:
        trader = traders[trader_id]
        if hasattr(trader, 'core'):
            core = trader.core
            if core.logical_id in mm_metrics:
                continue
            mm_metrics[core.logical_id] = {'logical_id': core.logical_id, 'ttype': core.ttype, 'final_wealth': core.mark_to_market_wealth(), 'final_inventory': core.inventory, 'avg_inventory': core.avg_inventory(), 'inventory_variance': core.inventory_variance(), 'max_drawdown': core.max_drawdown, 'fill_ratio': core.fill_ratio(), 'avg_quoted_spread': core.avg_quoted_spread(), 'avg_realised_spread': core.avg_realised_spread(), 'avg_fill_markout': core.avg_fill_markout(), 'trade_count': core.fill_count}
            if hasattr(core, 'export_policy'):
                mm_metrics[core.logical_id]['policy'] = core.export_policy()
        elif trader.ttype == 'INF':
            informed_wealths.append(trader.mark_to_market_wealth())
            informed_inventories.append(trader.inventory)
            informed_trade_counts.append(trader.n_trades)

    prices = [item['price'] for item in exchange.tape if item['type'] == 'Trade']
    returns = [prices[i] - prices[i - 1] for i in range(1, len(prices))]
    price_volatility = math.sqrt(rolling_variance(returns)) if len(returns) > 0 else None

    informed_count = len(informed_wealths)
    informed_metrics = {'count': informed_count, 'total_wealth': sum(informed_wealths), 'avg_wealth': rolling_mean(informed_wealths), 'total_inventory': sum(informed_inventories), 'avg_inventory': rolling_mean(informed_inventories), 'total_trades': sum(informed_trade_counts), 'avg_trades': rolling_mean(informed_trade_counts)}

    return {'session_id': sess_id, 'market': {'trade_count': len(prices), 'price_volatility': price_volatility, 'mean_spread': session_state.mean_spread(), 'final_public_price': session_state.public_price, 'final_true_value': session_state.true_value_at(session_state.time)}, 'informed_traders': informed_metrics, 'market_makers': mm_metrics}


def populate_market(trdrs_spec, traders, shuffle, vrbs):
    """
    Create a bunch of traders from traders-specification.
    Optionally shuffles the pack of buyers and the pack of sellers.
    :param trdrs_spec: the specification of the population of traders.
    :param traders: the list into which the newly-created traders traders will be written, as a return parameter
    :param shuffle: whether to shuffle the ordering of buyers/sellers within the respective list.
    :param vrbs: verbosity Boolean: if True, print a running commentary; if False, stay silent.
    :return: tuple (n_buyers, n_sellers)
    """
    # trdrs_spec is a list of buyer-specs and a list of seller-specs
    # each spec is (<trader type>, <number of this type of trader>, optionally: <params for this type of trader>)
    proptrader_balance = 500

    def trader_type(robottype, name, parameters):
        """
        Create a newly instantiated trader of the designated type.
        :param robottype: the 'ticker-symbol' abbreviation indicating what type of trader to create.
        :param name: this trader's trader-I.D. character string.
        :param parameters: a list of parameter values for this trader-type.
        :return: a newly created trader of the designated type.
        """
        balance = 0.00
        time0 = 0
        if robottype == 'ZIC':
            return TraderZIC('ZIC', name, balance, parameters, time0)
        elif robottype == 'SHVR':
            return TraderShaver('SHVR', name, balance, parameters, time0)
        elif robottype == 'INF':
            return TraderINF('INF', name, balance, parameters, time0)
        elif robottype in ('AMMD', 'AMMQ', 'AMMG'):
            return TraderAMM(robottype, name, proptrader_balance, parameters, time0)
        else:
            sys.exit('FATAL: don\'t know trader type %s\n' % robottype)

    def shuffle_traders(ttype_char, n, trader_list):
        """
        Shuffles the trader-I.D. character strings of the traders in trader_list
        :param ttype_char: the lead character on the trader-I.D. strings (B for buyer, S for seller, etc)
        :param n: how many traders of this type
        :param trader_list: the list of traders in which the shuffling happens
        :return: <nothing>
        """
        for swap in range(n):
            t1 = (n - 1) - swap
            t2 = random.randint(0, t1)
            t1name = '%c%02d' % (ttype_char, t1)
            t2name = '%c%02d' % (ttype_char, t2)
            trader_list[t1name].tid = t2name
            trader_list[t2name].tid = t1name
            temp = traders[t1name]
            trader_list[t1name] = trader_list[t2name]
            trader_list[t2name] = temp

    def unpack_params(trader_params):
        """
        Unpack the parameters for those trader-types that have them
        :param trader_params: the paramaters being passed to this trader.
        :return: the dictionary of parameters for this trader.
        """

        parameters = None

        if ttype in ('INF', 'AMMD', 'AMMQ', 'AMMG'):
            if type(trader_params) is dict:
                parameters = trader_params.copy()
            else:
                parameters = trader_params

        return parameters

    n_buyers = 0
    for bs in trdrs_spec['buyers']:
        ttype = bs[0]
        for b in range(bs[1]):
            tname = 'B%02d' % n_buyers  # buyer i.d. string
            if len(bs) > 2:
                # third part of the buyer-spec is params for this trader-type
                params = unpack_params(bs[2])
            else:
                params = unpack_params(None)
            traders[tname] = trader_type(ttype, tname, params)
            n_buyers = n_buyers + 1

    if n_buyers < 1:
        sys.exit('FATAL: no buyers specified\n')

    if shuffle:
        shuffle_traders('B', n_buyers, traders)

    n_sellers = 0
    for ss in trdrs_spec['sellers']:
        ttype = ss[0]
        for s in range(ss[1]):
            tname = 'S%02d' % n_sellers  # buyer i.d. string
            if len(ss) > 2:
                # third part of the buyer-spec is params for this trader-type
                params = unpack_params(ss[2])
            else:
                params = unpack_params(None)
            traders[tname] = trader_type(ttype, tname, params)
            n_sellers = n_sellers + 1

    if n_sellers < 1:
        sys.exit('FATAL: no sellers specified\n')

    if shuffle:
        shuffle_traders('S', n_sellers, traders)

    n_informedtraders = 0
    if 'informedtraders' in trdrs_spec and len(trdrs_spec['informedtraders']) > 0:
        for infs in trdrs_spec['informedtraders']:
            ttype = infs[0]
            for inf_index in range(infs[1]):
                tname = 'I%02d' % n_informedtraders
                if len(infs) > 2:
                    params = unpack_params(infs[2])
                else:
                    params = unpack_params(None)
                traders[tname] = trader_type(ttype, tname, params)
                n_informedtraders = n_informedtraders + 1

    if n_informedtraders > 0 and shuffle:
        shuffle_traders('I', n_informedtraders, traders)

    n_proptraders = 0
    if 'proptraders' in trdrs_spec and len(trdrs_spec['proptraders']) > 0:
        for pts in trdrs_spec['proptraders']:
            ttype = pts[0]
            for pt in range(pts[1]):
                if len(pts) > 2:
                    # third part of the buyer-spec is params for this trader-type
                    params = unpack_params(pts[2])
                else:
                    params = unpack_params(None)
                logical_id = 'MM%02d' % (n_proptraders // 2)
                if ttype == 'AMMD':
                    core = MarketMakerCoreDumb(ttype, logical_id, proptrader_balance, params, 0)
                elif ttype == 'AMMQ':
                    core = MarketMakerCoreQ(ttype, logical_id, proptrader_balance, params, 0)
                elif ttype == 'AMMG':
                    core = MarketMakerCoreGA(ttype, logical_id, proptrader_balance, params, 0)
                else:
                    sys.exit('FATAL: don\'t know prop trader type %s\n' % ttype)

                bid_name = 'P%02d' % n_proptraders
                bid_params = {'core': core, 'quote_side': 'Bid'}
                traders[bid_name] = trader_type(ttype, bid_name, bid_params)
                n_proptraders = n_proptraders + 1

                ask_name = 'P%02d' % n_proptraders
                ask_params = {'core': core, 'quote_side': 'Ask'}
                traders[ask_name] = trader_type(ttype, ask_name, ask_params)
                n_proptraders = n_proptraders + 1

    # NB markets with zero proptraders don't cause a fatal error

    if n_proptraders > 0 and shuffle:
        shuffle_traders('P', n_proptraders, traders)

    if vrbs:
        for t in range(n_buyers):
            tname = 'B%02d' % t
            print(traders[tname])
        for t in range(n_sellers):
            tname = 'S%02d' % t
            print(traders[tname])
        for t in range(n_proptraders):
            tname = 'P%02d' % t
            print(traders[tname])

    return {'n_buyers': n_buyers, 'n_sellers': n_sellers, 'n_informedtraders': n_informedtraders, 'n_proptraders': n_proptraders}


def customer_orders(time, traders, trader_stats, orders_sched, pending, vrbs):
    """
    Generate a list of new customer-orders to be issued to the traders in the immediate/near future,
    and a list of any existing customer-orders that need to be cancelled because they are overridden by new ones.
    :param time: the current time.
    :param traders: the population of traders.
    :param trader_stats: summary statistics about the population of traders.
    :param orders_sched: the supply/demand schedule from which the orders will be generated...
            os['timemode'] is either 'periodic', 'drip-fixed', 'drip-jitter', or 'random-arrivals';
            os['interval'] is number of seconds for a full cycle of replenishment;
            random-arrivals sequences will be normalised to ensure time of last replenishment <= interval.
            If a supply or demand schedule mode is "random" and more than one range is supplied in ranges[],
            then each time a price is generated one of the ranges is chosen equiprobably and the price is
            then generated uniform-randomly from that range.
            if len(range)==2, interpreted as min and max values on the schedule, specifying linear supply/demand curve.
            if len(range)==3, first two vals are min & max for linear sup/dem curves, and third value should be a
            callable function that generates a dynamic price offset; he offset value applies equally to the min & max,
            so gradient of linear sup/dem curves doesn't vary, but equilibrium price does.
            if len(range)==4, the third value is function that gives dynamic offset for schedule min, and 4th is a
            function giving dynamic offset for schedule max, so gradient of sup/dem linear curve can vary dynamically
            along with the varying equilibrium price.
    :param pending: the list of currently pending future orders if this is empty, generates a new one).
    :param vrbs: verbosity Boolean: if True, print a running commentary; if False, stay silent.
    :return: [new_pending, cancellations]:
            new_pending is list of new orders to be issued;
            cancellations is list of previously-issued orders now cancelled.
    """

    def sysmin_check(price):
        """ if price is less than system minimum price, issue a warning and clip the price to the minimum"""
        if price < bse_sys_minprice:
            print('WARNING: price < bse_sys_min -- clipped')
            price = bse_sys_minprice
        return price

    def sysmax_check(price):
        """ if price is greater than system maximum price, issue a warning and clip the price to the maximum"""
        if price > bse_sys_maxprice:
            print('WARNING: price > bse_sys_max -- clipped')
            price = bse_sys_maxprice
        return price

    def getorderprice(i, schedules, n, stepmode, orderissuetime):
        """
        Generate a price for an order, using the given supply/demand schedule, and specified step-mode.
        :param i: index of trader (position in list of traders).
        :param schedules: the supply/demand schedules.
        :param n: the number of traders that this schedule sup/dem is being applied to.
        :param stepmode: what type of steps to have between successive prices on the sup/dem schedule.
                stepmode=='fixed' => all steps are equal at one fixed size -- a "uniform-step" (see "jittered", below);
                stepmode=='jittered' => all steps are random, constrained to be within 2 uniform-steps of each other;
                stepmode=='random' => all steps are generated from a uniform distribution.
        :param orderissuetime: the time that this order will be issued at.
        :return: the price.
        """

        # does the first schedule range include optional dynamic offset function(s)?
        if len(schedules[0]) > 2:
            offsetfn = schedules[0][2]
            if callable(offsetfn[0]):
                # same offset for min and max
                offset_min = offsetfn[0](orderissuetime, *offsetfn[1])
                offset_max = offset_min
            else:
                sys.exit('FAIL: 3rd argument of sched in getorderprice() not callable')
            if len(schedules[0]) > 3:
                # if second offset function is specified, that applies only to the max value
                offsetfn = schedules[0][3]
                if callable(offsetfn):
                    # this function applies to max
                    offset_max = offsetfn(orderissuetime)
                else:
                    sys.exit('FAIL: 4th argument of sched in getorderprice() not callable')
        else:
            offset_min = 0.0
            offset_max = 0.0

        pmin = sysmin_check(offset_min + min(schedules[0][0], schedules[0][1]))
        pmax = sysmax_check(offset_max + max(schedules[0][0], schedules[0][1]))
        prange = pmax - pmin
        stepsize = prange / (n - 1)
        halfstep = round(stepsize / 2.0)

        if stepmode == 'fixed':
            order_price = pmin + int(i * stepsize)
        elif stepmode == 'jittered':
            order_price = pmin + int(i * stepsize) + random.randint(-halfstep, halfstep)
        elif stepmode == 'random':
            if len(schedules) > 1:
                # more than one schedule: choose one equiprobably
                s = random.randint(0, len(schedules) - 1)
                pmin = sysmin_check(min(schedules[s][0], schedules[s][1]))
                pmax = sysmax_check(max(schedules[s][0], schedules[s][1]))
            order_price = random.randint(int(pmin), int(pmax))
        else:
            sys.exit('FAIL: Unknown mode in schedule')
        order_price = sysmin_check(sysmax_check(order_price))
        return order_price

    def getissuetimes(n_traders, timemode, interval, shuffle, fittointerval):
        """
        Generate a list of issue/arrival times for a set of future customer-orders, over a specified time-interval.
        :param n_traders: how many traders need issue times (i.e., the number of customer orders to be generated)
        :param timemode: character-string specifying the temporal spacing of orders:
                timemode=='periodic'=> orders issued to all traders at the same instant in time, every time-interval;
                timemode=='drip-fixed'=> order interarrival time is exactly one timestep, for all orders;
                timemode=='drip-jitter'=> order interarrival time is (1+r)*timestep, r=U[0,timestep], for all orders;
                timemode=='random-arrivals'=> order interarrival time is random, for all orders.
        :param interval: the time-interval between successive order issuals/arrivals.
        :param shuffle: if True then shuffle the arrival times, randomising the sequence in which traders get orders.
        :param fittointerval: if True then final order arrives at exactly t+interval; else may be slightly later.
        :return: the list of issue times.
        """
        interval = float(interval)
        if n_traders < 1:
            sys.exit('FAIL: n_traders < 1 in getissuetime()')
        elif n_traders == 1:
            tstep = interval
        else:
            tstep = interval / (n_traders - 1)
        arrtime = 0
        issue_times = []
        for trdr in range(n_traders):
            if timemode == 'periodic':
                arrtime = interval
            elif timemode == 'drip-fixed':
                arrtime = trdr * tstep
            elif timemode == 'drip-jitter':
                arrtime = trdr * tstep + tstep * random.random()
            elif timemode == 'random-arrivals':
                interarrivaltime = random.expovariate(n_traders / interval)
                arrtime += interarrivaltime
            else:
                sys.exit('FAIL: unknown time-mode in getissuetimes()')
            issue_times.append(arrtime)
            # at this point, arrtime is the last arrival time

        if fittointerval and ((arrtime > interval) or (arrtime < interval)):
            # generated sum of interarrival times longer than the interval
            # squish them back so that last arrival falls at t=interval
            for trdr in range(n_traders):
                issue_times[trdr] = interval * (issue_times[trdr] / arrtime)
        # optionally randomly shuffle the times
        if shuffle:
            for trdr in range(n_traders):
                i = (n_traders - 1) - trdr
                j = random.randint(0, i)
                tmp = issue_times[i]
                issue_times[i] = issue_times[j]
                issue_times[j] = tmp
        return issue_times

    def getschedmode(t_now, order_schedules):
        """
        return the step-mode for supply/demand schedule at the current time
        :param t_now: the current time
        :param order_schedules: dictionary/list of order schedules
        :return: schedrange = the price range for this schedule; mode= the stepmode for this schedule
        """
        got_one = False
        schedrange = None
        stepmode = None
        for schedule in order_schedules:
            if (schedule['from'] <= t_now) and (t_now < schedule['to']):
                # within the timezone for this schedule
                schedrange = schedule['ranges']
                stepmode = schedule['stepmode']
                got_one = True
                break  # jump out the loop -- so the first matching timezone has priority over any others
        if not got_one:
            sys.exit('Fail: time=%5.2f not within any timezone in order_schedules=%s' % (t_now, order_schedules))
        return schedrange, stepmode

    n_buyers = trader_stats['n_buyers']
    n_sellers = trader_stats['n_sellers']

    shuffle_times = True

    cancellations = []

    if len(pending) < 1:
        # list of pending (to-be-issued) customer orders is empty, so generate a new one
        new_pending = []

        # demand side (buyers)
        issuetimes = getissuetimes(n_buyers, orders_sched['timemode'], orders_sched['interval'], shuffle_times, True)

        ordertype = 'Bid'
        (sched, mode) = getschedmode(time, orders_sched['dem'])
        for t in range(n_buyers):
            issuetime = time + issuetimes[t]
            tname = 'B%02d' % t
            orderprice = getorderprice(t, sched, n_buyers, mode, issuetime)
            order = Order(tname, ordertype, orderprice, 1, issuetime, chrono.time())
            new_pending.append(order)

        # supply side (sellers)
        issuetimes = getissuetimes(n_sellers, orders_sched['timemode'], orders_sched['interval'], shuffle_times, True)
        ordertype = 'Ask'
        (sched, mode) = getschedmode(time, orders_sched['sup'])
        for t in range(n_sellers):
            issuetime = time + issuetimes[t]
            tname = 'S%02d' % t
            orderprice = getorderprice(t, sched, n_sellers, mode, issuetime)
            # print('time %d sellerprice %d' % (time,orderprice))
            order = Order(tname, ordertype, orderprice, 1, issuetime, chrono.time())
            new_pending.append(order)
    else:
        # there are pending future orders: issue any whose timestamp is in the past
        new_pending = []
        for order in pending:
            if order.time < time:
                # this order should have been issued by now
                # issue it to the trader
                tname = order.tid
                response = traders[tname].add_order(order, vrbs)
                if vrbs:
                    print('Customer order: %s %s' % (response, order))
                if response == 'LOB_Cancel':
                    cancellations.append(tname)
                    if vrbs:
                        print('Cancellations: %s' % cancellations)
                # and then don't add it to new_pending (i.e., delete it)
            else:
                # this order stays on the pending list
                new_pending.append(order)
    return [new_pending, cancellations]


def market_session(sess_id, starttime, endtime, trader_spec, order_schedule, dumpfile_flags, sess_vrbs,
                   session_params=None):
    """
    One session in the market.
    :param sess_id: the character-string ID for this session, used in naming output files.
    :param starttime: the time the session starts.
    :param endtime: the time the sessiom ends.
    :param trader_spec: specification of the traders populating the market for this session.
    :param order_schedule: specification of the "customer orders" assigned to traders, i.e. the supply/demand schedule.
    :param dumpfile_flags: a dictionary of Boolean flags specifying which output files to be written for this session.
    :param sess_vrbs: verbosity: if True, output a running commentary on what is going on; if False, stay silent.
    :return: <nothing>.
    """

    def blotter_dump(session_id, trdrs):
        """
        Write the blotter for each trader.
        :param session_id: this market session's ID string (used for the filename).
        :param trdrs: the population of traders.
        :return: <nothing>
        """
        bdump = open(session_id+'_blotters.csv', 'w')
        for trdr in trdrs:
            bdump.write('%s, %d\n' % (trdrs[trdr].tid, len(trdrs[trdr].blotter)))
            for b in trdrs[trdr].blotter:
                bdump.write('%s, %s, %.3f, %d, %s, %s, %d\n'
                            % (traders[trdr].tid, b['type'], b['time'], b['price'], b['party1'], b['party2'], b['qty']))
        bdump.close()

    orders_verbose = False
    lob_verbose = False
    process_verbose = False
    respond_verbose = False
    bookkeep_verbose = False
    populate_verbose = False

    if dumpfile_flags['dump_lobs']:
        lobframes = open(sess_id + '_LOB_frames.csv', 'w')
    else:
        lobframes = None

    if dumpfile_flags['dump_avgbals']:
        avg_bals = open(sess_id + '_avg_balance.csv', 'w')
    else:
        avg_bals = None
        
    if dumpfile_flags['dump_tape']:
        # NB writing transactions only -- not writing cancellations
        tape_dump = open(sess_id + '_tape.csv', 'w')
    else:
        tape_dump = None
        
    # initialise the exchange
    exchange = Exchange()
    session_state = SessionState(starttime, endtime, session_params)

    # create a bunch of traders
    traders = {}
    trader_stats = populate_market(trader_spec, traders, True, populate_verbose)
    for trader in traders.values():
        trader.attach_session_state(session_state)

    # timestep set so that can process all traders in one second
    # NB minimum interarrival time of customer orders may be much less than this!!
    timestep = 1.0 / float(trader_stats['n_buyers'] + trader_stats['n_sellers'] +
                           trader_stats['n_informedtraders'] + trader_stats['n_proptraders'])

    session_duration = float(endtime - starttime)

    time = starttime

    pending_cust_orders = []

    if sess_vrbs:
        print('\n%s;  ' % sess_id)

    while time < endtime:

        # how much time left, as a percentage?
        time_left = (endtime - time) / session_duration

        if sess_vrbs:
            print('\n\n%s; t=%08.2f (%4.1f/100) ' % (sess_id, time, time_left*100))

        lob = exchange.publish_lob(time, lobframes, lob_verbose)
        session_state.update_public_state(time, lob)

        [pending_cust_orders, kills] = customer_orders(time, traders, trader_stats,
                                                       order_schedule, pending_cust_orders, orders_verbose)

        # if any newly-issued customer orders mean quotes on the LOB need to be cancelled, kill them
        if len(kills) > 0:
            # if verbose : print('Kills: %s' % (kills))
            for kill in kills:
                # if verbose : print('lastquote=%s' % traders[kill].lastquote)
                if traders[kill].lastquote is not None:
                    # if verbose : print('Killing order %s' % (str(traders[kill].lastquote)))
                    # NB if exchange.del_order() third argument = None then cancellations not written to tape file.
                    # exchange.del_order(time, traders[kill].lastquote, tape_dump, sess_vrbs)
                    exchange.del_order(time, traders[kill].lastquote, None, sess_vrbs)

        # get a limit-order quote (or None) from a randomly chosen trader
        tid = list(traders.keys())[random.randint(0, len(traders) - 1)]

        lob = exchange.publish_lob(time, lobframes, lob_verbose)
        session_state.update_public_state(time, lob)
        order = traders[tid].getorder(time, time_left, lob)
        if sess_vrbs:
            print('trader=%s order=%s' % (tid, order))

        if order is None and traders[tid].cancel_requested and traders[tid].lastquote is not None:
            exchange.del_order(time, traders[tid].lastquote, None, sess_vrbs)
            traders[tid].n_quotes = 0
            traders[tid].lastquote = None
            traders[tid].clear_cancel_request()
            lob = exchange.publish_lob(time, lobframes, lob_verbose)
            session_state.update_public_state(time, lob)

        if order is not None:
            if len(traders[tid].orders) > 0:
                if order.otype == 'Ask' and order.price < traders[tid].orders[0].price:
                    sys.exit('Bad ask')
                if order.otype == 'Bid' and order.price > traders[tid].orders[0].price:
                    sys.exit('Bad bid')
            # send order to exchange
            traders[tid].n_quotes = 1
            trade = exchange.process_order(time, order, tape_dump, process_verbose)
            lob = exchange.publish_lob(time, lobframes, lob_verbose)
            session_state.update_public_state(time, lob)
            if trade is not None:
                session_state.record_trade(trade, order)
                session_state.update_public_state(time, lob)
                # trade occurred,
                # so the counterparties update order lists and blotters
                traders[trade['party1']].bookkeep(time, trade, order, bookkeep_verbose)
                traders[trade['party2']].bookkeep(time, trade, order, bookkeep_verbose)
                if dumpfile_flags['dump_avgbals']:
                    trade_stats(sess_id, traders, avg_bals, time, lob)

            # traders respond to whatever happened
            lob = exchange.publish_lob(time, lobframes, lob_verbose)
            session_state.update_public_state(time, lob)
            for t in traders:
                # NB respond just updates trader's internal variables
                # doesn't alter the LOB, so processing each trader in
                # sequence (rather than random/shuffle) isn't a problem
                traders[t].respond(time, lob, trade, respond_verbose)

        time = time + timestep

    # session has ended

    # write trade_stats for this session (NB could use this to write end-of-session summary only)
    if dumpfile_flags['dump_avgbals']:
        final_lob = exchange.publish_lob(time, lobframes, lob_verbose)
        session_state.update_public_state(time, final_lob)
        trade_stats(sess_id, traders, avg_bals, time, final_lob)
        avg_bals.close()

    if dumpfile_flags['dump_blotters']:
        # record the blotter for each trader
        blotter_dump(sess_id, traders)

    if dumpfile_flags['dump_lobs']:
        lobframes.close()

    return collect_session_metrics(sess_id, traders, exchange, session_state)
